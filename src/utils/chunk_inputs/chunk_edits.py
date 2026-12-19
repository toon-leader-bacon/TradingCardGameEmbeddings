"""Chunk edits, and SelectedEdit: the ChunkMod that edits the chunks a
selection chooses.

Edits: drop (weight 0), dim (weight times a draw in [low, high]), mask
(the chunk becomes its key's masked chunk), blend with the key mean (the
vector moves toward its key's mean by a draw in [low, high]) and noise
(Gaussian, relative to the key's scale). Drop, dim and mask are their own
specs; blend and noise need the run's key statistics, so their specs
build a separate edit holding the aligned tensors.

Every edit returns a new ChunkBatch, draws only from the caller's
generator and reads no device value.
"""

from dataclasses import dataclass
from typing import Protocol

import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.key_normalization import KeyNormalization
from src.encoder_model.chunked.key_statistics import UnseenKeyPolicy
from src.schema.game_id import GameId
from src.utils.chunk_inputs.chunk_draws import uniform_between
from src.utils.chunk_inputs.chunk_mod_building import (
    BuiltAsIs,
    ChunkModContext,
    SpecOf,
)
from src.utils.chunk_inputs.chunk_selections import (
    ChunkSelection,
    ChunkSelectionSpec,
)
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_inputs.mod_stage import ModStage


class ChunkEdit(Protocol):
    """Strategy: one edit of the chosen chunks of a batch."""

    @property
    def stage(self) -> ModStage:
        """POINTER for an edit of ids or weights alone (mask, drop),
        VECTOR for one of vectors or a scaled weight (dim, blend, noise).
        Inputs: none. Output: ModStage. Side effects: none. Exceptions: none."""
        ...

    @property
    def draws_randomly(self) -> bool:
        """False when edited() gives the same result for any generator.
        Inputs: none. Output: bool. Side effects: none. Exceptions: none."""
        ...

    def edited(
        self,
        batch: ChunkBatch,
        chosen: torch.Tensor,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        """Inputs: batch (game's cards), chosen (bool [B, C], only real
            chunks), game, tables, generator (on the batch's device).
        Output: a new ChunkBatch; unchosen chunks unchanged.
        Side effects: advances generator. Exceptions: none."""
        ...


# A config edit's parameters
ChunkEditSpec = SpecOf[ChunkEdit]


@dataclass(frozen=True, eq=False)
class SelectedEdit:
    """ChunkMod: edit what selection chooses."""

    selection: ChunkSelection
    edit: ChunkEdit

    @property
    def draws_randomly(self) -> bool:
        """As ChunkMod.draws_randomly: random if either part is."""
        return self.selection.draws_randomly or self.edit.draws_randomly

    @property
    def stage(self) -> ModStage:
        """As ChunkMod.stage: its edit's."""
        return self.edit.stage

    @property
    def added_slots(self) -> int:
        """As ChunkMod.added_slots: an edit adds no chunks."""
        return 0

    def applied_to(
        self,
        batch: ChunkBatch,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        """As ChunkMod.applied_to: the selection's choice, then the edit.

        Example:
            >>> SelectedEdit(RateSelection(0.1), DropEdit()).applied_to(
            ...     batch, GameId.MTG, tables, generator)
        """
        chosen = self.selection.chosen(batch, game, generator)
        return self.edit.edited(batch, chosen, game, tables, generator)


@dataclass(frozen=True)
class SelectedEditSpec:
    """A configured selection and edit (a ChunkModSpec)."""

    selection: ChunkSelectionSpec
    edit: ChunkEditSpec

    def built(self, context: ChunkModContext) -> SelectedEdit:
        """Both parts built in context.

        Inputs: context. Output: SelectedEdit. Side effects: none.
        Exceptions: ValueError as either part's built.

        Example:
            >>> SelectedEditSpec(DeckKeyGroupsSpec(), MaskEdit()).built(context)
        """
        return SelectedEdit(self.selection.built(context), self.edit.built(context))


@dataclass(frozen=True)
class DropEdit(BuiltAsIs):
    """Chosen chunks' weights become 0."""

    @property
    def stage(self) -> ModStage:
        """As ChunkEdit.stage: a weight of 0."""
        return ModStage.POINTER

    @property
    def draws_randomly(self) -> bool:
        """As ChunkEdit.draws_randomly."""
        return False

    def edited(
        self,
        batch: ChunkBatch,
        chosen: torch.Tensor,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        """As ChunkEdit.edited.

        Example:
            >>> DropEdit().edited(batch, chosen, GameId.MTG, tables, generator).weights
        """
        weights = batch.weights.masked_fill(chosen, 0.0)
        return ChunkBatch(batch.vectors, weights, batch.key_ids)


@dataclass(frozen=True)
class DimEdit(BuiltAsIs):
    """Chosen chunks' weights times a draw uniform in [low, high], each
    chunk its own draw (0 < low <= high < 1)."""

    low: float = 0.25
    high: float = 0.75

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless 0 < low <= high < 1."""
        if not 0.0 < self.low <= self.high < 1.0:
            raise ValueError(
                f"dim needs 0 < low <= high < 1, got {self.low}, {self.high}"
            )

    @property
    def stage(self) -> ModStage:
        """As ChunkEdit.stage: a scaled weight, beside whitening."""
        return ModStage.VECTOR

    @property
    def draws_randomly(self) -> bool:
        """As ChunkEdit.draws_randomly: a fixed factor when low == high."""
        return self.low < self.high

    def edited(
        self,
        batch: ChunkBatch,
        chosen: torch.Tensor,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        """As ChunkEdit.edited.

        Example:
            >>> DimEdit().edited(batch, chosen, GameId.MTG, tables, generator).weights
        """
        weights = batch.weights
        factors = uniform_between(
            tuple(weights.shape), self.low, self.high, generator, weights.device
        )
        dimmed = torch.where(chosen, weights * factors, weights)
        return ChunkBatch(batch.vectors, dimmed, batch.key_ids)


@dataclass(frozen=True)
class MaskEdit(BuiltAsIs):
    """Chosen chunks become their key's masked chunk in game's X (same
    weight and key). A chunk whose key game has no masked chunk for (a
    whole-card chunk, or one borrowed from another game) is left as it is.
    """

    @property
    def stage(self) -> ModStage:
        """As ChunkEdit.stage: swaps a chunk id."""
        return ModStage.POINTER

    @property
    def draws_randomly(self) -> bool:
        """As ChunkEdit.draws_randomly."""
        return False

    def edited(
        self,
        batch: ChunkBatch,
        chosen: torch.Tensor,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        """As ChunkEdit.edited.

        Example:
            >>> MaskEdit().edited(batch, chosen, GameId.MTG, tables, generator)
        """
        chunks = tables.chunks_of(game)

        # The masked chunk of each slot's key, and whether game has one
        masked_ids = chunks.masked_chunk_ids[batch.key_ids.long()].long()
        maskable = chosen & (masked_ids != chunks.pad_row)

        # Swap the chosen maskable vectors for them
        return _with_vectors(batch, maskable, chunks.table[masked_ids].float())


@dataclass(frozen=True)
class KeyMeanBlendSpec:
    """Blend with the key mean (0 <= low <= high <= 1; 1 is the mean
    itself)."""

    low: float = 0.0
    high: float = 1.0

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless 0 <= low <= high <= 1."""
        if not 0.0 <= self.low <= self.high <= 1.0:
            raise ValueError(
                f"blend needs 0 <= low <= high <= 1, got {self.low}, {self.high}"
            )

    def built(self, context: ChunkModContext) -> "KeyMeanBlend":
        """The blend over the run's key statistics, aligned to the
        tables' registry by name.

        Inputs: context. Output: KeyMeanBlend on the tables' device.
        Side effects: none.
        Exceptions: ValueError if context has no statistics.

        Example:
            >>> KeyMeanBlendSpec(0.0, 1.0).built(context).centres.shape
        """
        if context.statistics is None:
            raise ValueError("blend needs the run's key statistics; it has none")
        centres, _ = _aligned_buffers(context)
        return KeyMeanBlend(self, centres)


@dataclass(frozen=True, eq=False)
class KeyMeanBlend:
    """Chosen chunks move toward their key's centre: v + a (centre - v),
    a uniform in [spec.low, spec.high] per chunk.

    spec: the configured amounts.
    centres: float32 [K, d] by registry id: each fitted key's mean, the
        global mean for every other id (KeyNormalization's GLOBAL_FALLBACK
        centres).
    """

    spec: KeyMeanBlendSpec
    centres: torch.Tensor

    @property
    def stage(self) -> ModStage:
        """As ChunkEdit.stage: edits vectors."""
        return ModStage.VECTOR

    @property
    def draws_randomly(self) -> bool:
        """As ChunkEdit.draws_randomly: a fixed amount when low == high."""
        return self.spec.low < self.spec.high

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if centres is not float32 [K, d]."""
        _require_key_rows("centres", self.centres)

    def edited(
        self,
        batch: ChunkBatch,
        chosen: torch.Tensor,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        """As ChunkEdit.edited.

        Example:
            >>> blend.edited(batch, chosen, GameId.MTG, tables, generator)
        """
        vectors = batch.vectors
        amounts = uniform_between(
            (batch.card_count, vectors.shape[1], 1),
            self.spec.low,
            self.spec.high,
            generator,
            vectors.device,
        )
        targets = self.centres[batch.key_ids.long()]
        return _with_vectors(batch, chosen, vectors + amounts * (targets - vectors))


@dataclass(frozen=True)
class KeyScaledNoiseSpec:
    """Noise relative to the key scale (std > 0)."""

    std: float = 0.1

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError unless std > 0."""
        if not self.std > 0:
            raise ValueError(f"noise std must be > 0, got {self.std}")

    def built(self, context: ChunkModContext) -> "KeyScaledNoise":
        """The noise over the run's key scales: ones without statistics or
        without scales (the noise is then absolute).

        Inputs: context. Output: KeyScaledNoise on the tables' device.
        Side effects: none. Exceptions: none.

        Example:
            >>> KeyScaledNoiseSpec(0.1).built(context).scales.shape
        """
        if context.statistics is None:
            tables = context.tables
            shape = (len(tables.registry), tables.frozen_stages.width)
            ones = torch.ones(shape, dtype=torch.float32, device=tables.device)
            return KeyScaledNoise(self, ones)
        _, scales = _aligned_buffers(context)
        return KeyScaledNoise(self, scales)


@dataclass(frozen=True, eq=False)
class KeyScaledNoise:
    """Chosen chunks plus Gaussian noise: v + spec.std * scale[key] *
    N(0, 1).

    spec: the configured std.
    scales: float32 [K, d] by registry id: each fitted key's scale, the
        global scale for every other id, ones when the run has no scales.
    """

    spec: KeyScaledNoiseSpec
    scales: torch.Tensor

    @property
    def stage(self) -> ModStage:
        """As ChunkEdit.stage: edits vectors."""
        return ModStage.VECTOR

    @property
    def draws_randomly(self) -> bool:
        """As ChunkEdit.draws_randomly."""
        return True

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if scales is not float32 [K, d]."""
        _require_key_rows("scales", self.scales)

    def edited(
        self,
        batch: ChunkBatch,
        chosen: torch.Tensor,
        game: GameId,
        tables: ChunkTables,
        generator: torch.Generator,
    ) -> ChunkBatch:
        """As ChunkEdit.edited.

        Example:
            >>> noise.edited(batch, chosen, GameId.MTG, tables, generator)
        """
        vectors = batch.vectors
        normal = torch.randn(vectors.shape, generator=generator, device=vectors.device)
        noise = self.spec.std * self.scales[batch.key_ids.long()] * normal
        return _with_vectors(batch, chosen, vectors + noise)


def _with_vectors(
    batch: ChunkBatch, chosen: torch.Tensor, vectors: torch.Tensor
) -> ChunkBatch:
    """batch with vectors in the chosen slots (weights and keys kept).

    Private helper - consumers MaskEdit, KeyMeanBlend, KeyScaledNoise.
    Inputs: batch, chosen (bool [B, C]), vectors (float32 [B, C, d]).
    Output: ChunkBatch. Side effects: none. Exceptions: none.
    """
    edited = torch.where(chosen.unsqueeze(2), vectors, batch.vectors)
    return ChunkBatch(edited, batch.weights, batch.key_ids)


def _aligned_buffers(context: ChunkModContext) -> tuple[torch.Tensor, torch.Tensor]:
    """The run's statistics as (centres, scales) [K, d] by registry id on
    the tables' device: KeyNormalization.from_statistics's buffers under
    GLOBAL_FALLBACK (the context already checked they fit the run).

    Private helper - consumers KeyMeanBlendSpec, KeyScaledNoiseSpec.
    Inputs: context (statistics not None). Output: two float32 tensors.
    Side effects: none. Exceptions: none.
    """
    assert context.statistics is not None  # both callers check first
    tables = context.tables
    normalization = KeyNormalization.from_statistics(
        context.statistics, tables.registry, UnseenKeyPolicy.GLOBAL_FALLBACK
    )
    return normalization.centres.to(tables.device), normalization.scales.to(
        tables.device
    )


def _require_key_rows(label: str, rows: torch.Tensor) -> None:
    """Raise unless rows is float32 [K, d] (metadata only).

    Private helper - consumers KeyMeanBlend, KeyScaledNoise.
    Inputs: label, rows. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    if rows.dtype != torch.float32 or rows.dim() != 2:
        raise ValueError(
            f"{label} must be float32 [K, d], got {rows.dtype} {tuple(rows.shape)}"
        )

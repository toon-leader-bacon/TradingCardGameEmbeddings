"""Chunk edits, and SelectedEdit: the ChunkMod that edits the chunks a
selection chooses.

Edits: drop (weight 0), dim (weight times a draw in [low, high]), mask
(the chunk becomes its key's masked chunk), blend with the key mean (the
vector moves toward its key's mean by a draw in [low, high]) and noise
(Gaussian, relative to the key's scale). Drop, dim and mask are their own
specs; blend and noise need the run's key statistics, so their specs
build a separate edit holding the aligned tensors.

Every edit returns a new ChunkBatch, draws only from the caller's
generator and reads no device value. The pointer edits (drop, mask) have
host forms (PointerEdit.planned_over, planned_pointer_mods.py); a
SelectedEdit in stage 2 plans as one, in stage 3 as its selection's host
form plus its edit, an entry of the run's vector mod table
(chain_planning.py). The vector edits (dim, blend, noise) are also
VectorEdits: edited_where edits the selected slots of a planned batch,
with no game (the device stage, planned_assembly.py); their ChunkEdit
form is that over the chosen chunks.
"""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.key_normalization import KeyNormalization
from src.encoder_model.chunked.key_statistics import UnseenKeyPolicy
from src.schema.game_id import GameId
from src.utils.chunk_mods.chunk_draws import uniform_between
from src.utils.chunk_mods.chunk_mod_building import (
    BuiltAsIs,
    ChunkModContext,
    SpecOf,
)
from src.utils.chunk_mods.chunk_selections import (
    ChunkSelection,
    ChunkSelectionSpec,
)
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.planned_pointer_mods import (
    PlannedDrop,
    PlannedMask,
    PlannedSubtreeMask,
    run_wide_masked_ids,
)
from src.utils.chunk_mods.planned_selections import PlannedKeyGroupSelection
from src.utils.step_planning.host_selections import HostSelection
from src.utils.step_planning.mod_stage import ModStage
from src.utils.step_planning.pointer_mods import HostPointerMod


class ChunkEdit(Protocol):
    """Strategy: one edit of the chosen chunks of a batch. A vector edit
    must compare and hash by value (its spec): the vector mod table
    shares one entry per equal edit, so an identity-equal edit would take
    one entry per build."""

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


@runtime_checkable
class VectorEdit(Protocol):
    """A stage-3 edit's device form: elementwise on the selected slots of
    a planned batch, reading only the slots' run-wide key ids (no game,
    no tables). Never raises a weight from 0 (the planned batch's absent
    cards stay absent by it). Compares and hashes by value
    (VectorModTable)."""

    @property
    def draws_randomly(self) -> bool:
        """As ChunkEdit.draws_randomly. Inputs: none. Output: bool.
        Side effects: none. Exceptions: none."""
        ...

    def edited_where(
        self, batch: ChunkBatch, selected: torch.Tensor, generator: torch.Generator
    ) -> ChunkBatch:
        """Inputs: batch (a planned step's, any games), selected (bool, the
            batch's slot shape, only real slots), generator (on the
            batch's device; value draws at fixed shape).
        Output: a new ChunkBatch; unselected slots unchanged.
        Side effects: advances generator. Exceptions: none."""
        ...


@runtime_checkable
class PointerEdit(Protocol):
    """A stage-2 edit with a host form."""

    def planned_over(
        self, selection: HostSelection, tables: ChunkTables
    ) -> HostPointerMod:
        """Its host form editing what selection chooses (built once per
        run).

        Inputs: selection (the host form of its mod's selection), tables.
        Output: HostPointerMod. Side effects: host reads of the tables it
            needs. Exceptions: none.
        """
        ...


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

    def planned(self, tables: ChunkTables) -> HostPointerMod:
        """As chain_planning.PointerMod.planned: its edit's host form over
        its selection's.

        Inputs: tables. Output: HostPointerMod.
        Side effects: as the parts' planned. Exceptions: ValueError if its
            edit has no stage-2 form (a vector edit plans through the
            vector mod table instead).

        Example:
            >>> SelectedEdit(RateSelection(0.1), DropEdit()).planned(tables)
        """
        if not isinstance(self.edit, PointerEdit):
            raise ValueError(
                f"{type(self.edit).__name__} is a vector edit, not a stage-2 one"
            )
        return self.edit.planned_over(self.selection.planned(tables), tables)

    def planned_selection(self, tables: ChunkTables) -> HostSelection:
        """As chain_planning.VectorMod.planned_selection: its selection's
        host form (the device edits what it chooses).

        Inputs: tables. Output: HostSelection.
        Side effects: as the selection's planned. Exceptions: ValueError as
            the selection's planned.

        Example:
            >>> SelectedEdit(RateSelection(0.1), DimEdit()).planned_selection(tables)
        """
        return self.selection.planned(tables)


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

    def planned_over(
        self, selection: HostSelection, tables: ChunkTables
    ) -> PlannedDrop:
        """As PointerEdit.planned_over.

        Example:
            >>> DropEdit().planned_over(PlannedRateSelection(0.1), tables)
        """
        return PlannedDrop(selection)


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
        return self.edited_where(batch, chosen, generator)

    def edited_where(
        self, batch: ChunkBatch, selected: torch.Tensor, generator: torch.Generator
    ) -> ChunkBatch:
        """As VectorEdit.edited_where.

        Example:
            >>> DimEdit().edited_where(batch, selected, generator).weights
        """
        weights = batch.weights
        factors = uniform_between(
            tuple(weights.shape), self.low, self.high, generator, weights.device
        )
        dimmed = torch.where(selected, weights * factors, weights)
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

    def planned_over(
        self, selection: HostSelection, tables: ChunkTables
    ) -> PlannedMask | PlannedSubtreeMask:
        """As PointerEdit.planned_over: subtree masking under a key-group
        selection (a masked key hides its subtree as one chunk), a slot
        mask under any other.

        Example:
            >>> MaskEdit().planned_over(FixedKeysSpec(keys).built(context)
            ...     .planned(tables), tables)
        """
        masked = run_wide_masked_ids(tables)
        # Only the key-group form carries targets; any other (and any
        # future wrapper of one) masks slot by slot
        if isinstance(selection, PlannedKeyGroupSelection):
            return PlannedSubtreeMask(selection, masked)
        return PlannedMask(selection, masked)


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

    def __eq__(self, other: object) -> bool:
        """Equal by spec (the vector mod table's one entry per spec): a
        run builds every edit from one context, so within a run equal
        specs hold the same statistics.
        Inputs: other. Output: bool. Side effects: none. Exceptions: none."""
        return isinstance(other, KeyMeanBlend) and other.spec == self.spec

    def __hash__(self) -> int:
        """As __eq__: by spec. Inputs: none. Output: int. Side effects:
        none. Exceptions: none."""
        return hash((type(self), self.spec))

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
        return self.edited_where(batch, chosen, generator)

    def edited_where(
        self, batch: ChunkBatch, selected: torch.Tensor, generator: torch.Generator
    ) -> ChunkBatch:
        """As VectorEdit.edited_where: the centres by the slots' key ids.

        Example:
            >>> blend.edited_where(batch, selected, generator)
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
        return _with_vectors(batch, selected, vectors + amounts * (targets - vectors))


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

    def __eq__(self, other: object) -> bool:
        """Equal by spec (the vector mod table's one entry per spec): a
        run builds every edit from one context, so within a run equal
        specs hold the same statistics.
        Inputs: other. Output: bool. Side effects: none. Exceptions: none."""
        return isinstance(other, KeyScaledNoise) and other.spec == self.spec

    def __hash__(self) -> int:
        """As __eq__: by spec. Inputs: none. Output: int. Side effects:
        none. Exceptions: none."""
        return hash((type(self), self.spec))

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
        return self.edited_where(batch, chosen, generator)

    def edited_where(
        self, batch: ChunkBatch, selected: torch.Tensor, generator: torch.Generator
    ) -> ChunkBatch:
        """As VectorEdit.edited_where: the scales by the slots' key ids.

        Example:
            >>> noise.edited_where(batch, selected, generator)
        """
        vectors = batch.vectors
        normal = torch.randn(vectors.shape, generator=generator, device=vectors.device)
        noise = self.spec.std * self.scales[batch.key_ids.long()] * normal
        return _with_vectors(batch, selected, vectors + noise)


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

"""Chunk edit specs, and SelectedEditSpec: a config's edit of the slots a
selection chooses.

Edits: drop (weight 0), mask (the chunk becomes its key's masked chunk),
dim (weight times a draw in [low, high]), blend with the key mean (the
vector moves toward its key's mean by a draw in [low, high]) and noise
(Gaussian, relative to the key's scale). Each places its built form over
its selection's host form (ChunkEditSpec.staged_over): drop and mask are
stage-2 host forms (planned_pointer_mods.py); dim, blend and noise are
stage-3 VectorMods, the host choosing the slots and the edit's device
form (a VectorEdit, vector_mods.py) editing them inside the planner's
device stage (planned_assembly.py). Blend and noise need the run's key
statistics, so their specs build a separate edit holding the aligned
tensors.

Every vector edit returns a new ChunkBatch, draws only from the caller's
generator and reads no device value.
"""

from dataclasses import dataclass
from typing import Protocol

import torch

from src.encoder_model.chunked.chunk_batch import ChunkBatch
from src.encoder_model.chunked.key_normalization import KeyNormalization
from src.encoder_model.chunked.key_statistics import UnseenKeyPolicy
from src.utils.chunk_mods.chunk_draws import uniform_between
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.chunk_selections import SelectionSpec
from src.utils.chunk_mods.planned_pointer_mods import (
    PlannedDrop,
    PlannedMask,
    PlannedSubtreeMask,
    run_wide_masked_ids,
)
from src.utils.chunk_mods.planned_selections import PlannedKeyGroupSelection
from src.utils.chunk_mods.staged_chain import StagedChain
from src.utils.chunk_mods.vector_mods import VectorEdit, VectorMod
from src.utils.step_planning.host_selections import HostSelection


class ChunkEditSpec(Protocol):
    """Factory Method: a configured edit (drop, mask, dim, blend, noise)
    -> its built form over a selection, for one run."""

    def staged_over(
        self, selection: HostSelection, context: ChunkModContext
    ) -> StagedChain:
        """Its form built for one run, editing what selection chooses, as a
        one-mod chain at FIELD_DEPTH: a pointer edit in pointer_mods, a
        vector edit in vector_mods.

        Inputs: selection (the host form of its mod's selection), context.
        Output: StagedChain.
        Side effects: host reads of the tables it needs.
        Exceptions: ValueError if it cannot fit the context.
        """
        ...


@dataclass(frozen=True)
class SelectedEditSpec:
    """A configured selection and edit (a ChunkModSpec)."""

    selection: SelectionSpec
    edit: ChunkEditSpec

    def staged(self, context: ChunkModContext) -> StagedChain:
        """As ChunkModSpec.staged: the selection built, then the edit over it.

        Exceptions: ValueError as either part.

        Example:
            >>> SelectedEditSpec(DeckKeyGroupsSpec(), MaskEdit()).staged(context)
            StagedChain(pointer_mods=(PlannedSubtreeMask(...),))
        """
        return self.edit.staged_over(self.selection.built(context), context)


def vector_chain_of(selection: HostSelection, edit: VectorEdit) -> StagedChain:
    """A one-mod chain of edit over selection, in vector_mods.

    Inputs: selection, edit. Output: StagedChain. Side effects: none.
    Exceptions: none.

    Example:
        >>> vector_chain_of(PlannedRateSelection(0.1), DimEdit()).vector_mods
        (VectorMod(...),)
    """
    return StagedChain(vector_mods=(VectorMod(selection, edit),))


@dataclass(frozen=True)
class DropEdit:
    """Chosen slots' weights become 0 (stage 2)."""

    def staged_over(
        self, selection: HostSelection, context: ChunkModContext
    ) -> StagedChain:
        """As ChunkEditSpec.staged_over.

        Example:
            >>> DropEdit().staged_over(PlannedRateSelection(0.1), context)
            StagedChain(pointer_mods=(PlannedDrop(...),))
        """
        return StagedChain(pointer_mods=(PlannedDrop(selection),))


@dataclass(frozen=True)
class MaskEdit:
    """Chosen slots become their key's masked chunk in the segment's game
    (stage 2). A slot whose key that game has no masked chunk for (a
    whole-card chunk, or one borrowed from another game) is left as it is.
    """

    def staged_over(
        self, selection: HostSelection, context: ChunkModContext
    ) -> StagedChain:
        """As ChunkEditSpec.staged_over: subtree masking under a key-group
        selection (a masked key hides its subtree as one chunk), a slot
        mask under any other.

        Example:
            >>> MaskEdit().staged_over(DeckKeyGroupsSpec().built(context), context)
            StagedChain(pointer_mods=(PlannedSubtreeMask(...),))
        """
        masked = run_wide_masked_ids(context.tables)
        # Only the key-group form carries targets; any other masks slot by slot
        if isinstance(selection, PlannedKeyGroupSelection):
            return StagedChain(pointer_mods=(PlannedSubtreeMask(selection, masked),))
        return StagedChain(pointer_mods=(PlannedMask(selection, masked),))


@dataclass(frozen=True)
class DimEdit:
    """Chosen slots' weights times a draw uniform in [low, high], each
    slot its own draw (0 < low <= high < 1); its own spec and VectorEdit."""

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
    def draws_randomly(self) -> bool:
        """As VectorEdit.draws_randomly: a fixed factor when low == high."""
        return self.low < self.high

    def staged_over(
        self, selection: HostSelection, context: ChunkModContext
    ) -> StagedChain:
        """As ChunkEditSpec.staged_over: itself over selection.

        Example:
            >>> DimEdit().staged_over(PlannedRateSelection(0.1), context).vector_mods
            (VectorMod(...),)
        """
        return vector_chain_of(selection, self)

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

    def staged_over(
        self, selection: HostSelection, context: ChunkModContext
    ) -> StagedChain:
        """As ChunkEditSpec.staged_over: the blend over the run's key
        statistics, aligned to the tables' registry by name.

        Exceptions: ValueError if context has no statistics.

        Example:
            >>> KeyMeanBlendSpec().staged_over(selection, context).vector_mods[0].edit
            KeyMeanBlend(...)
        """
        if context.statistics is None:
            raise ValueError("blend needs the run's key statistics; it has none")
        centres, _ = _aligned_buffers(context)
        return vector_chain_of(selection, KeyMeanBlend(self, centres))


@dataclass(frozen=True, eq=False)
class KeyMeanBlend:
    """VectorEdit: chosen slots move toward their key's centre:
    v + a (centre - v), a uniform in [spec.low, spec.high] per slot.

    spec: the configured amounts.
    centres: float32 [K, d] by registry id, on the tables' device: each
        fitted key's mean, the global mean for every other id
        (KeyNormalization's GLOBAL_FALLBACK centres).
    """

    spec: KeyMeanBlendSpec
    centres: torch.Tensor

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if centres is not float32 [K, d]."""
        _require_key_rows("centres", self.centres)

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
    def draws_randomly(self) -> bool:
        """As VectorEdit.draws_randomly: a fixed amount when low == high."""
        return self.spec.low < self.spec.high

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

    def staged_over(
        self, selection: HostSelection, context: ChunkModContext
    ) -> StagedChain:
        """As ChunkEditSpec.staged_over: the noise over the run's key
        scales, ones without statistics (the noise is then absolute).

        Example:
            >>> KeyScaledNoiseSpec(0.1).staged_over(selection, context)
        """
        if context.statistics is None:
            tables = context.tables
            shape = (len(tables.registry), tables.frozen_stages.width)
            scales = torch.ones(shape, dtype=torch.float32, device=tables.device)
        else:
            _, scales = _aligned_buffers(context)
        return vector_chain_of(selection, KeyScaledNoise(self, scales))


@dataclass(frozen=True, eq=False)
class KeyScaledNoise:
    """VectorEdit: chosen slots plus Gaussian noise:
    v + spec.std * scale[key] * N(0, 1).

    spec: the configured std.
    scales: float32 [K, d] by registry id, on the tables' device: each
        fitted key's scale, the global scale for every other id, ones when
        the run has no statistics.
    """

    spec: KeyScaledNoiseSpec
    scales: torch.Tensor

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if scales is not float32 [K, d]."""
        _require_key_rows("scales", self.scales)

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
    def draws_randomly(self) -> bool:
        """As VectorEdit.draws_randomly."""
        return True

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

    Private helper - consumers KeyMeanBlend, KeyScaledNoise.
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

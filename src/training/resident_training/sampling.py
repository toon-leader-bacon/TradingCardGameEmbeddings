"""Sampling: one source's positive structures -> one TrainingBatch.

A batch is G groups of k cards, B = G x k rows, laid out group by group:
rows g*k .. g*k + k - 1 are group g's, the first of them its anchor (a
star's anchor; any member of a clique). Positives follow the group's
shape, so the two masks come from the layout (device aranges), never
from extraction:

- clique (DeckSampler): every pair of a group's cards is positive;
- star (NeighbourSampler): only anchor-neighbour pairs, both directions;
  neighbour-neighbour pairs of one group are neither positive nor
  negative;
- self pairs (SelfPairSampler): a group is one card, repeated k times
  under k distinct variant slots; every copy pair is positive (a clique
  of copies), every other card a negative.

Diagonal pairs (a row with itself) are neither. No structure's group
holds a card twice (PositiveStructures' invariant), so the positives are
the layout's own, and a self-pair group's copies, which the sampler
makes, are each other's positives; two rows of the same card in
different groups are neither positive nor negative. The layout part of
both masks depends only on the group shape, B, k and the device, so it is
built once per combination
(_layout_masks, memoized); each draw copies the positive layout and
removes the same-card pairs from the negative one. Any other pair from
two group slots is a negative. Groups are drawn uniformly with replacement
(O(G) per step, as the replica drew its anchors), so a small structure
serves any G; a group drawn twice fills two slots, and its two copies'
other-card pairs count as negatives, the plan's v1 rule for a card in
another group (cross-group accidental positives are a Later item).
Every draw runs on the structures' device, from the caller's generator,
with no host read (rule 1) and no per-group Python loop.
"""

import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass
from collections.abc import Sequence
from typing import Callable, Generic, Protocol, TypeVar

import numpy as np
import torch

from src.schema.game_id import GameId
from src.schema.splits import Split
from src.training.resident_training.card_inputs import CardInputs
from src.training.resident_training.game_tensors import GameTensors
from src.training.resident_training.positive_groups import (
    CsrRows,
    DeckGroups,
    NeighbourLists,
    P,
    SingleCardGroups,
    SizedGroups,
)
from src.training.resident_training.variants.variant_factory import TEST_SLOT


@dataclass(frozen=True)
class SamplerSpec:
    """groups_per_batch: G, >= 1. cards_per_group: k, >= 2 (k = 2: one
    anchor-positive pair per group). The batch size is derived, never
    configured."""

    groups_per_batch: int
    cards_per_group: int = 2

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError if groups_per_batch < 1 or
            cards_per_group < 2."""
        if self.groups_per_batch < 1:
            raise ValueError(
                f"groups_per_batch must be at least 1, got {self.groups_per_batch}"
            )
        if self.cards_per_group < 2:
            raise ValueError(
                f"cards_per_group must be at least 2, got {self.cards_per_group}"
            )

    @property
    def batch_size(self) -> int:
        """B = G x k. Inputs: none. Output: int. Side effects: none.
        Exceptions: none.

        Example:
            >>> SamplerSpec(256).batch_size
            512
        """
        return self.groups_per_batch * self.cards_per_group


@dataclass(frozen=True, eq=False)
class TrainingBatch:
    """One step's batch: device tensors only, no checks (rule 2).

    game, split: where it was drawn.
    rows: int64 [B], card rows, group by group.
    variants: int64 [B], each row's slot: for decks and stars drawn from
        variant_weights on TRAIN and TEST_SLOT on TEST; for self pairs
        distinct within a group (TEST: the anchor on TEST_SLOT, its
        copies on other slots).
    positives: bool [B, B]: (i, j) j is a positive of anchor i.
    negatives: bool [B, B]: j is a negative of i (another group, another
        card). positives & negatives is all False; the diagonal is False
        in both.
    """

    game: GameId
    split: Split
    rows: torch.Tensor
    variants: torch.Tensor
    positives: torch.Tensor
    negatives: torch.Tensor


class Sampler(Protocol[P]):
    """Draws batches from one kind of positive structure."""

    @property
    def spec(self) -> SamplerSpec:
        """G and k. Inputs: none. Output: SamplerSpec.
        Side effects: none. Exceptions: none."""
        ...

    def draw(
        self, tensors: GameTensors[P], split: Split, generator: torch.Generator
    ) -> TrainingBatch:
        """One batch from tensors' split structures.

        Inputs: tensors, split (TRAIN or TEST), generator (on tensors'
            device).
        Output: TrainingBatch on tensors' device.
        Side effects: advances generator. Exceptions: none at draw time
            (GroupSource asked require_fits once).
        """
        ...

    def require_fits(self, tensors: GameTensors[P], source_name: str) -> None:
        """Refuse tensors this sampler cannot serve at its k (checked once,
        by GroupSource; never per step).

        Inputs: tensors, source_name (for the message).
        Output: none. Side effects: none.
        Exceptions: ValueError naming source_name.
        """
        ...


# The structures of the samplers whose groups must hold k cards
S = TypeVar("S", bound=SizedGroups)


def require_groups_hold_k(
    structures: SizedGroups, spec: SamplerSpec, source_name: str
) -> None:
    """Every group of structures holds at least spec.cards_per_group cards.

    Inputs: structures (one split's), spec, source_name.
    Output: none. Side effects: none.
    Exceptions: ValueError naming the source, the split and the smallest
        group when a group is smaller than k.

    Example:
        >>> require_groups_hold_k(groups, SamplerSpec(256, 2), "mtg.decks")
    """
    split = structures.split
    if structures.min_cards_per_group < spec.cards_per_group:
        raise ValueError(
            f"{source_name}: a {split} group holds {structures.min_cards_per_group} "
            f"cards, fewer than cards_per_group {spec.cards_per_group} (built "
            "for another k)"
        )


class _GroupSampler(ABC, Generic[P]):
    """Template Method: the steps every sampler shares (pick G
    groups, gather each group's k rows, draw their variant slots, build
    the two masks); subclasses say how a group's k rows are chosen, which
    pairs inside a group are positive, and what they need to fit; they may
    override how slots are drawn."""

    def __init__(self, spec: SamplerSpec) -> None:
        """Inputs: spec. Output: none. Side effects: none.
        Exceptions: none."""
        self._spec = spec

    @property
    def spec(self) -> SamplerSpec:
        """See Sampler. Inputs: none. Output: SamplerSpec.
        Side effects: none. Exceptions: none."""
        return self._spec

    def draw(
        self, tensors: GameTensors[P], split: Split, generator: torch.Generator
    ) -> TrainingBatch:
        """See Sampler.

        Example:
            >>> DeckSampler(SamplerSpec(256, 2)).draw(tensors, Split.TRAIN, gen).rows.shape
            torch.Size([512])
        """
        groups_per_batch = self._spec.groups_per_batch
        structures = tensors.positives_for(split)

        # Pick G groups, uniformly with replacement
        group_ids = _uniform_group_ids(
            structures.group_count, groups_per_batch, generator, structures.device
        )

        # Each group's k card rows, anchor first, then their variant slots
        # (after the rows, so the generator's stream is fixed): [G, k] -> [B]
        rows = self._group_rows(structures, group_ids, generator).reshape(-1)
        variants = self._variant_slots(
            tensors.inputs, split, groups_per_batch, generator
        ).reshape(-1)

        # The two masks from the cached layout, as fresh tensors: positives
        # are the layout's own, negatives lose the same-card pairs
        positive_layout, negative_layout = _layout_masks(
            type(self)._positive_pairs,
            rows.shape[0],
            self._spec.cards_per_group,
            rows.device,
        )
        positives = positive_layout.clone()
        other_card = rows.unsqueeze(1) != rows.unsqueeze(0)
        negatives = negative_layout & other_card
        return TrainingBatch(
            tensors.inputs.rows.game, split, rows, variants, positives, negatives
        )

    @abstractmethod
    def _group_rows(
        self, structures: P, group_ids: torch.Tensor, generator: torch.Generator
    ) -> torch.Tensor:
        """The k card rows of each picked group, anchor first.

        Inputs: structures (one split's), group_ids (int64 [G]),
            generator. Output: int64 [G, k]. Side effects: advances
            generator. Exceptions: none.
        """
        ...

    @staticmethod
    @abstractmethod
    def _positive_pairs(
        same_group: torch.Tensor, is_anchor: torch.Tensor
    ) -> torch.Tensor:
        """Which ordered pairs of the batch the group's shape makes
        positive (the diagonal may be included; _layout_masks drops it).
        Static and pure, so _layout_masks can memoize its result per
        (B, k, device).

        Inputs: same_group (bool [B, B], True on the diagonal too),
            is_anchor (bool [B], each group's first row).
        Output: bool [B, B] inside same_group.
        Side effects: none. Exceptions: none.
        """
        ...

    def _variant_slots(
        self,
        inputs: CardInputs,
        split: Split,
        group_count: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Each batch row's variant slot, group by group. Default: every row
        independent (_independent_variant_slots over G x k rows), reshaped.

        Inputs: inputs, split, group_count (G), generator.
        Output: int64 [G, k] on inputs' device.
        Side effects: advances generator on TRAIN. Exceptions: none.
        """
        k = self._spec.cards_per_group
        slots = _independent_variant_slots(inputs, split, group_count * k, generator)
        return slots.reshape(group_count, k)

    @abstractmethod
    def require_fits(self, tensors: GameTensors[P], source_name: str) -> None:
        """See Sampler."""
        ...


class _SizedGroupSampler(_GroupSampler[S]):
    """The deck and neighbour samplers' shared base: every group holds at
    least k cards (checked against each split's min_cards_per_group)."""

    def require_fits(self, tensors: GameTensors[S], source_name: str) -> None:
        """See Sampler: require_groups_hold_k on the TRAIN and TEST
        structures.

        Example:
            >>> DeckSampler(SamplerSpec(256, 2)).require_fits(tensors, "mtg.decks")
        """
        for structures in (tensors.positives.train, tensors.positives.test):
            require_groups_hold_k(structures, self._spec, source_name)


def _clique_pairs(same_group: torch.Tensor, is_anchor: torch.Tensor) -> torch.Tensor:
    """Private helper - the positive pairs of DeckSampler and
    SelfPairSampler (each binds it as _positive_pairs, so _layout_masks
    keeps one cache entry for both): every pair of one group (the diagonal
    is dropped by _layout_masks).

    Inputs: same_group (bool [B, B]), is_anchor (bool [B], unused).
    Output: same_group. Side effects: none. Exceptions: none.
    """
    return same_group


class DeckSampler(_SizedGroupSampler[DeckGroups]):
    """Satisfies Sampler[DeckGroups]: G decks, k distinct members of each,
    drawn uniformly; a clique (every ordered pair inside a group)."""

    def _group_rows(
        self,
        structures: DeckGroups,
        group_ids: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """See _GroupSampler. Uniform, without replacement."""
        positions = distinct_member_positions(
            structures.decks,
            group_ids,
            self._spec.cards_per_group,
            generator,
            weights=None,
        )
        return structures.decks.members[positions].long()

    # A clique, every pair of one group (see _clique_pairs)
    _positive_pairs = staticmethod(_clique_pairs)


class NeighbourSampler(_SizedGroupSampler[NeighbourLists]):
    """Satisfies Sampler[NeighbourLists]: G anchors, each with k - 1
    distinct neighbours (uniform, or in proportion to the teacher
    cosines with weighted_neighbours); a star (anchor-neighbour pairs
    only, both directions)."""

    def __init__(self, spec: SamplerSpec, weighted_neighbours: bool) -> None:
        """Inputs: spec, weighted_neighbours. Output: none.
        Side effects: none. Exceptions: none."""
        super().__init__(spec)
        self._weighted_neighbours = weighted_neighbours

    def _group_rows(
        self,
        structures: NeighbourLists,
        group_ids: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """See _GroupSampler: [anchor, k - 1 neighbours]."""
        neighbours = structures.neighbours
        positions = distinct_member_positions(
            neighbours,
            group_ids,
            self._spec.cards_per_group - 1,
            generator,
            weights=neighbours.weights if self._weighted_neighbours else None,
        )
        anchors = structures.anchors[group_ids].long().unsqueeze(1)
        return torch.cat([anchors, neighbours.members[positions].long()], dim=1)

    @staticmethod
    def _positive_pairs(
        same_group: torch.Tensor, is_anchor: torch.Tensor
    ) -> torch.Tensor:
        """See _GroupSampler: a star, pairs of one group with the anchor on
        either side; neighbour-neighbour pairs stay out."""
        return same_group & (is_anchor.unsqueeze(1) | is_anchor.unsqueeze(0))


class SelfPairSampler(_GroupSampler[SingleCardGroups]):
    """Satisfies Sampler[SingleCardGroups]: G cards drawn uniformly (with
    replacement), each repeated k times under k distinct variant slots; a
    clique of copies (every copy pair positive). Every other card in the
    batch is a negative."""

    # A clique of copies (see _clique_pairs)
    _positive_pairs = staticmethod(_clique_pairs)

    def _group_rows(
        self,
        structures: SingleCardGroups,
        group_ids: torch.Tensor,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """See _GroupSampler: each picked card k times (no draw).

        Example:
            >>> sampler._group_rows(groups, torch.tensor([0, 3]), gen).shape
            torch.Size([2, 2])
        """
        cards = structures.cards[group_ids].long()
        return cards.unsqueeze(1).expand(-1, self._spec.cards_per_group)

    def _variant_slots(
        self,
        inputs: CardInputs,
        split: Split,
        group_count: int,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """k distinct slots per group. TRAIN: Gumbel top-k over
        log(variant_weights) (zero weights never drawn). TEST: TEST_SLOT
        first, then k - 1 distinct slots the same way with TEST_SLOT's
        weight masked out.

        Inputs: inputs, split (TRAIN or TEST), group_count (G), generator.
        Output: int64 [G, k] on inputs' device.
        Side effects: advances generator (TRAIN and TEST).
        Exceptions: none (require_fits checked the slots).

        Example:
            >>> sampler._variant_slots(inputs, Split.TEST, 4, gen)[:, 0]
            tensor([0, 0, 0, 0])
        """
        k = self._spec.cards_per_group
        log_weights = torch.log(inputs.variant_weights)

        # TRAIN: every copy's slot drawn, distinct within the group
        if split is Split.TRAIN:
            return _distinct_slots(log_weights, group_count, k, generator)

        # TEST: the anchor on the TEST slot, the others drawn from the rest
        others = log_weights.clone()
        others[TEST_SLOT] = float("-inf")
        anchors = torch.full(
            (group_count, 1), TEST_SLOT, dtype=torch.int64, device=log_weights.device
        )
        rest = _distinct_slots(others, group_count, k - 1, generator)
        return torch.cat([anchors, rest], dim=1)

    def require_fits(
        self, tensors: GameTensors[SingleCardGroups], source_name: str
    ) -> None:
        """See Sampler: require_self_pair_slots on X's variant weights
        (inputs.variant_spec.weights(), host values, no device read).

        Example:
            >>> SelfPairSampler(SamplerSpec(256, 2)).require_fits(tensors, "mtg.misfits")
        """
        weights = tensors.inputs.variant_spec.weights()
        require_self_pair_slots(weights, self._spec.cards_per_group, source_name)


def require_self_pair_slots(weights: Sequence[float], k: int, where: str) -> None:
    """A self-pair group's k copies need k distinct variant slots: at least
    k slots with weight > 0. That also covers TEST, whose anchor takes
    TEST_SLOT (weighted or not) and whose other k - 1 copies need k - 1
    positive-weight slots besides it: k positive slots always leave at
    least k - 1 that are not TEST_SLOT.

    Inputs: weights (each slot's TRAIN draw probability, length V), k
        (cards_per_group, >= 2), where (the source or section, for the
        message).
    Output: none. Side effects: none.
    Exceptions: ValueError f"{where}: self pairs need {k} variant slots
        with weight > 0 (one per copy), inputs: has {n}".

    Example:
        >>> require_self_pair_slots((0.5, 0.25, 0.25), 2, "config.positives.misfits")
    """
    # Counted as the draw sees them (float32 X weights), so a weight that
    # underflows there is not counted
    positive = int((np.asarray(weights, dtype=np.float32) > 0).sum())
    if positive < k:
        raise ValueError(
            f"{where}: self pairs need {k} variant slots with weight > 0 "
            f"(one per copy), inputs: has {positive}"
        )


def distinct_member_positions(
    groups: CsrRows,
    group_ids: torch.Tensor,
    count: int,
    generator: torch.Generator,
    weights: torch.Tensor | None,
) -> torch.Tensor:
    """For each picked group, count distinct positions into groups.members,
    uniformly (weights None) or in proportion to weights, without
    replacement: one top-k over random keys padded to
    groups.max_group_size (log(w) plus Gumbel noise when weighted, uniform
    keys otherwise; padding keyed -inf, below every real key since every
    weight is >= NEIGHBOUR_WEIGHT_FLOOR), so no per-group loop. Public so
    tests can check the distribution directly.

    Inputs: groups, group_ids (int64 [G]), count (<= every picked group's
        size: GroupSource checked min_cards_per_group against k),
        generator, weights (float32 aligned with groups.members, all >=
        NEIGHBOUR_WEIGHT_FLOOR, or None).
    Output: int64 [G, count] positions into groups.members.
    Side effects: advances generator.
    Exceptions: none at draw time.

    Example:
        >>> distinct_member_positions(decks, torch.tensor([0, 5]), 2, gen, None).shape
        torch.Size([2, 2])
    """
    device = groups.offsets.device
    starts = groups.offsets[group_ids]
    sizes = groups.offsets[group_ids + 1] - starts
    # One column per possible member; columns past a group's size are padding
    within = torch.arange(groups.max_group_size, device=device)
    real = within.unsqueeze(0) < sizes.unsqueeze(1)
    uniform = torch.rand(
        (group_ids.shape[0], groups.max_group_size), generator=generator, device=device
    )
    keys = uniform
    if weights is not None:
        # Gumbel top-k: log(w) + Gumbel noise draws without replacement
        # in proportion to w; padding columns point at a real member
        # (clamped) and are masked below
        positions = (starts.unsqueeze(1) + within).clamp(max=weights.shape[0] - 1)
        keys = torch.log(weights[positions]) + _gumbel_noise(uniform)
    keys = keys.masked_fill(~real, float("-inf"))
    return starts.unsqueeze(1) + keys.topk(count, dim=1).indices


def _distinct_slots(
    log_weights: torch.Tensor, draws: int, count: int, generator: torch.Generator
) -> torch.Tensor:
    """Private helper - single consumer is SelfPairSampler._variant_slots.
    draws independent draws of count distinct slots each, without
    replacement, by Gumbel top-k over log_weights (one rand of [draws, V];
    sorted by key, so column 0 is drawn in proportion to the weights and
    the rest follow the Plackett-Luce order).

    Inputs: log_weights (float [V]; -inf for slots never drawn; at least
        count finite, which require_fits checked), draws, count, generator.
    Output: int64 [draws, count] on log_weights' device.
    Side effects: advances generator. Exceptions: none.
    """
    uniform = torch.rand(
        (draws, log_weights.shape[0]), generator=generator, device=log_weights.device
    )
    keys = log_weights.unsqueeze(0) + _gumbel_noise(uniform)
    return keys.topk(count, dim=1).indices


def _gumbel_noise(uniform: torch.Tensor) -> torch.Tensor:
    """Private helper - consumers are distinct_member_positions and
    _distinct_slots: -log(-log(u)), u clamped to the dtype's tiny.

    Inputs: uniform (float, in [0, 1)). Output: same shape and dtype.
    Side effects: none. Exceptions: none.
    """
    tiny = torch.finfo(uniform.dtype).tiny
    return -torch.log(-torch.log(uniform.clamp(min=tiny)))


def _uniform_group_ids(
    group_count: int,
    groups_per_batch: int,
    generator: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    """Private helper - single consumer is _GroupSampler.draw.

    Inputs: group_count (>= 1: SplitPositives refuses an empty structure),
        groups_per_batch, generator, device.
    Output: int64 [G], uniform over [0, group_count), with replacement
        (O(G), whatever group_count is).
    Side effects: advances generator. Exceptions: none.
    """
    return torch.randint(
        group_count, (groups_per_batch,), generator=generator, device=device
    )


def _independent_variant_slots(
    inputs: CardInputs, split: Split, batch_size: int, generator: torch.Generator
) -> torch.Tensor:
    """Private helper - single consumer is _GroupSampler._variant_slots.

    Inputs: inputs, split, batch_size, generator.
    Output: int64 [B] on inputs' device: TRAIN draws each row's slot
        independently from inputs.variant_weights (one multinomial with
        replacement); TEST is TEST_SLOT everywhere.
    Side effects: advances generator on TRAIN. Exceptions: none.
    """
    device = inputs.features.device
    if split is Split.TRAIN:
        return torch.multinomial(
            inputs.variant_weights, batch_size, replacement=True, generator=generator
        )
    return torch.full((batch_size,), TEST_SLOT, dtype=torch.int64, device=device)


@functools.lru_cache(maxsize=32)
def _layout_masks(
    positive_pairs: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    batch_size: int,
    cards_per_group: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Private helper - single consumer is _GroupSampler.draw. The
    group-by-group layout's two masks, built on device from aranges once
    per (shape, B, k, device) and then reused (memoized: a run holds one
    or two entries). The returned tensors are shared: read them, never
    write them.

    Inputs: positive_pairs (a sampler class's _positive_pairs, which
        names the group shape), batch_size (B), cards_per_group (k),
        device.
    Output: (positive layout bool [B, B]: positive_pairs(same_group,
        is_anchor) without the diagonal, with same_group i // k == j // k
        and is_anchor i % k == 0; negative layout bool [B, B]:
        ~same_group).
    Side effects: fills the memo. Exceptions: none.
    """
    positions = torch.arange(batch_size, device=device)
    group = positions // cards_per_group
    same_group = group.unsqueeze(1) == group.unsqueeze(0)
    is_anchor = positions % cards_per_group == 0
    off_diagonal = positions.unsqueeze(1) != positions.unsqueeze(0)
    return positive_pairs(same_group, is_anchor) & off_diagonal, ~same_group

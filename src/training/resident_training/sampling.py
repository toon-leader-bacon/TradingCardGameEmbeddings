"""Sampling: one source's positive structures -> one TrainingBatch.

A batch is G groups of k cards, B = G x k rows, laid out group by group:
rows g*k .. g*k + k - 1 are group g's, the first of them its anchor (a
star's anchor; any member of a clique). Positives follow the group's
shape, so the two masks come from the layout (device aranges), never
from extraction:

- clique (DeckSampler): every pair of a group's cards is positive;
- star (NeighbourSampler): only anchor-neighbour pairs, both directions;
  neighbour-neighbour pairs of one group are neither positive nor
  negative.

Self pairs and two rows of the same card are neither. The layout part of
both masks depends only on the group shape, B, k and the device, so it is
built once per combination (_layout_masks, memoized) and each draw only
removes the same-card pairs. A pair from two
group slots is a negative. Groups are drawn uniformly with replacement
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
from typing import Callable, Generic, Protocol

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
    variants: int64 [B], each row's slot (drawn from variant_weights on
        TRAIN, TEST_SLOT on TEST).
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
            (GroupSource checked every group holds at least k cards).
        """
        ...


class _GroupSampler(ABC, Generic[P]):
    """Template Method: the steps every sampler shares (pick G
    groups, gather each group's k rows, draw variant slots, build the two
    masks); subclasses say how a group's k rows are chosen and which
    pairs inside a group are positive."""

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

        # Each group's k card rows, anchor first: [G, k] -> [B]
        rows = self._group_rows(structures, group_ids, generator).reshape(-1)

        # Each row's variant slot, then the two masks: the cached layout's,
        # less the same-card pairs
        variants = _variant_slots(tensors.inputs, split, rows.shape[0], generator)
        positive_layout, negative_layout = _layout_masks(
            type(self)._positive_pairs,
            rows.shape[0],
            self._spec.cards_per_group,
            rows.device,
        )
        other_card = rows.unsqueeze(1) != rows.unsqueeze(0)
        positives = positive_layout & other_card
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
        positive, before same-card pairs are removed. Static and pure, so
        _layout_masks can memoize its result per (B, k, device).

        Inputs: same_group (bool [B, B], True on the diagonal too),
            is_anchor (bool [B], each group's first row).
        Output: bool [B, B] inside same_group.
        Side effects: none. Exceptions: none.
        """
        ...


class DeckSampler(_GroupSampler[DeckGroups]):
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

    @staticmethod
    def _positive_pairs(
        same_group: torch.Tensor, is_anchor: torch.Tensor
    ) -> torch.Tensor:
        """See _GroupSampler: a clique, every pair of one group (the
        diagonal goes with the same-card pairs)."""
        return same_group


class NeighbourSampler(_GroupSampler[NeighbourLists]):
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
        tiny = torch.finfo(uniform.dtype).tiny
        gumbel = -torch.log(-torch.log(uniform.clamp(min=tiny)))
        keys = torch.log(weights[positions]) + gumbel
    keys = keys.masked_fill(~real, float("-inf"))
    return starts.unsqueeze(1) + keys.topk(count, dim=1).indices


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


def _variant_slots(
    inputs: CardInputs, split: Split, batch_size: int, generator: torch.Generator
) -> torch.Tensor:
    """Private helper - single consumer is _GroupSampler.draw.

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
        is_anchor), with same_group i // k == j // k and is_anchor
        i % k == 0; negative layout bool [B, B]: ~same_group).
    Side effects: fills the memo. Exceptions: none.
    """
    positions = torch.arange(batch_size, device=device)
    group = positions // cards_per_group
    same_group = group.unsqueeze(1) == group.unsqueeze(0)
    is_anchor = positions % cards_per_group == 0
    return positive_pairs(same_group, is_anchor), ~same_group

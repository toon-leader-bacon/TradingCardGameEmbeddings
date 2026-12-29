"""The contrastive dojos' graders over a headless HeadBank (its one
constant: each dojo's `temperature`), plans/archive/step_program.md build step 3.

InfoNceGrader and TeacherKlGrader compute one similarity matrix over a
block's units (every read of every lesson, flat), never a loop over
pairs. A unit is compared only with units of lessons of its own scope
id; padding lessons and unused reads are in no comparison. Which pairs
are positive, and which a style ignores beyond that, is its PairRule
(Strategy, by the shape's reduction):

- CardPairs (single card): pairs of one lesson (a clique, or a star's
  pairs touching read 0), weighted by the product of the reads' answers;
  the rest of a lesson, and the same card elsewhere, ignored.
- PartPairs (cross slice, slice match, card in contexts): a lesson's
  reads in parts of part_width columns; pairs of one lesson in different
  parts positive, of one part ignored, and the same identity elsewhere
  (the card, or slice match's multiset key) ignored.
- MissingCardPairs (missing card): a context and a lone card are
  positive when they miss the same card (any lessons); contexts against
  contexts and cards against cards ignored.

Each anchor's term is the InfoNCE core's (info_nce_terms, at the
anchor's dojo's temperature) and its baseline the constant-logit term of
the same masks, so a baseline counts what else shares the step. A dojo's
value is the mean over its anchors with a positive, as info_nce's.
TeacherKlGrader compares each card with every other card of its scope
(teacher_kl_terms); OddOneOutGrader grades each lesson alone (its k + 1
cards' fit, cross-entropy of the intruder's place, weighted by the
lesson's validity).

The per-anchor formulas are the loss cores' (src/dojos/loss/), shared
with today's style losses; tests/training/resident/
test_contrastive_graders.py holds the two equal on one-dojo steps.
"""

from typing import NamedTuple, Protocol

import torch
from torch import Tensor

from src.dojos.loss.info_nce import constant_logit_terms, info_nce_terms
from src.dojos.loss.teacher_kl import teacher_kl_terms, uniform_kl_terms
from src.dojos.resident.contrastive.odd_one_out_style import fit_logits
from src.dojos.resident.contrastive.positive_source import PositiveLayout
from src.dojos.resident.graders import (
    DojoTallies,
    UnitPooling,
    block_units,
    tallies_of,
)
from src.dojos.resident.head_banks import HeadBank
from src.utils.step_planning.step_input import BatchArrays, LessonBlock

# The headless bank's one constant: each dojo's temperature
TEMPERATURE = "temperature"

# Contrastive heads pool decks by their mean (no query, no placeholder)
_MEAN_POOLING = UnitPooling(None, None)


class PairUnits(NamedTuple):
    """A block's units, flat (lesson-major: unit l R + r is lesson l's
    read r).

    vectors: float [m, D]. lessons, columns: int64 [m]. present: bool
    [m] (a used read of a weighted lesson). card_ids: int64 [m] (the
    batch's card id at a card read, -1 at a deck read). heads: int64 [m]
    (padding clamped to 0). scopes: int64 [m] (0 for an unscoped block).
    answers: [m, ...], each read's answer (a lesson's per-read answers,
    zeros past them: the rules read these, never the block's shape).
    """

    vectors: Tensor
    lessons: Tensor
    columns: Tensor
    present: Tensor
    card_ids: Tensor
    heads: Tensor
    scopes: Tensor
    answers: Tensor


class UnitPairs(NamedTuple):
    """A rule's pairs over the units: positive and ignored bool [m, m]
    (before scope, presence and the diagonal), weights float [m] (each
    unit's; a pair's weight is the product)."""

    positive: Tensor
    ignored: Tensor
    weights: Tensor


class PairRule(Protocol):
    """Strategy: a contrastive style's pairs over a block's units."""

    def pairs(self, units: PairUnits) -> UnitPairs:
        """The style's positives, its own ignored pairs and unit weights.

        Inputs: units (their per-read answers included).
        Output: UnitPairs. Side effects: none. Exceptions: none.

        Example:
            >>> CardPairs(PositiveLayout.CLIQUE).pairs(units)
        """
        ...


class CardPairs:
    """Satisfies PairRule: the single card style's (clique or star)."""

    def __init__(self, layout: PositiveLayout) -> None:
        """Inputs: layout (the shape's positives setting). Output: none.
        Side effects: none. Exceptions: none."""
        self._layout = layout

    def pairs(self, units: PairUnits) -> UnitPairs:
        """See PairRule: answers are the reads' weights.

        Example:
            >>> CardPairs(PositiveLayout.STAR).pairs(units).weights.shape
            torch.Size([1024])
        """
        same_lesson = _same(units.lessons)
        positive = same_lesson
        if self._layout is PositiveLayout.STAR:
            is_anchor = units.columns == 0
            positive = same_lesson & (is_anchor[:, None] | is_anchor[None, :])
        ignored = (same_lesson | _same(units.card_ids)) & ~positive
        return UnitPairs(positive, ignored, units.answers.float())


class PartPairs:
    """Satisfies PairRule: a lesson's reads in parts of part_width; keyed
    takes each read's identity from the answers (slice match's multiset
    keys), else from its card."""

    def __init__(self, part_width: int, keyed: bool) -> None:
        """Inputs: part_width (>= 1), keyed. Output: none.
        Side effects: none. Exceptions: none."""
        self._part_width = part_width
        self._keyed = keyed

    def pairs(self, units: PairUnits) -> UnitPairs:
        """See PairRule: weights 1.

        Example:
            >>> PartPairs(2, keyed=False).pairs(units).positive.shape
            torch.Size([64, 64])
        """
        same_lesson = _same(units.lessons)
        same_part = same_lesson & _same(units.columns // self._part_width)
        positive = same_lesson & ~same_part
        identities = units.answers.long() if self._keyed else units.card_ids
        ignored = same_part | (_same(identities) & ~positive)
        return UnitPairs(positive, ignored, torch.ones_like(units.vectors[:, 0]))


class MissingCardPairs:
    """Satisfies PairRule: reads [context (a deck), lone card]."""

    def pairs(self, units: PairUnits) -> UnitPairs:
        """See PairRule: each unit keyed by its lesson's lone card;
        weights 1.

        Example:
            >>> MissingCardPairs().pairs(units).ignored.shape
            torch.Size([64, 64])
        """
        is_card = units.columns == 1
        lone_cards = torch.where(is_card, units.card_ids, -1)
        keys = torch.zeros_like(lone_cards).index_add(0, units.lessons, lone_cards + 1)
        same_side = _same(is_card)
        positive = ~same_side & _same(keys[units.lessons])
        return UnitPairs(positive, same_side, torch.ones_like(units.vectors[:, 0]))


class InfoNceGrader:
    """Satisfies Grader: InfoNCE over a block's units under its rule."""

    def __init__(self, rule: PairRule) -> None:
        """Inputs: rule. Output: none. Side effects: none.
        Exceptions: none."""
        self._rule = rule

    def grade(
        self,
        bank: HeadBank,
        lessons: LessonBlock,
        embeddings: Tensor,
        batch: BatchArrays,
    ) -> DojoTallies:
        """See Grader: one masked similarity matrix; each anchor's term
        and baseline summed per lesson, counted as its anchors.

        Example:
            >>> InfoNceGrader(CardPairs(PositiveLayout.CLIQUE)).grade(bank, block, e, batch)
        """
        # The units and the rule's pairs, in scope
        units = pair_units(embeddings, batch, lessons)
        pairs = self._rule.pairs(units)
        comparable = _comparable(units)
        positive = pairs.positive & comparable
        ignored = ~comparable | (pairs.ignored & ~positive)
        weights = pairs.weights[:, None] * pairs.weights[None, :]
        positives = torch.where(positive, weights, 0.0)

        # Each anchor's terms at its dojo's temperature, summed per lesson
        temperatures = bank.constant_of(TEMPERATURE)[units.heads][:, None]
        terms = info_nce_terms(units.vectors, positives, ignored, temperatures)
        baselines = constant_logit_terms(positives, ignored)
        return _lesson_tallies(
            lessons, units, terms.losses, baselines.losses, terms.anchors, bank
        )


class TeacherKlGrader:
    """Satisfies Grader: teacher-KL over a block's card units, each
    compared with every other card of its scope (answers: each read's
    teacher vector)."""

    def grade(
        self,
        bank: HeadBank,
        lessons: LessonBlock,
        embeddings: Tensor,
        batch: BatchArrays,
    ) -> DojoTallies:
        """See Grader: each comparing unit's KL and uniform baseline.

        Example:
            >>> TeacherKlGrader().grade(bank, block, embeddings, batch).values
        """
        units = pair_units(embeddings, batch, lessons)
        compared = _comparable(units) & ~_same(units.card_ids)
        targets = units.answers.float()
        temperatures = bank.constant_of(TEMPERATURE)[units.heads][:, None]
        values = teacher_kl_terms(units.vectors, targets, compared, temperatures)
        baselines = uniform_kl_terms(targets, compared, temperatures)
        return _lesson_tallies(
            lessons, units, values, baselines, compared.any(dim=1), bank
        )


class OddOneOutGrader:
    """Satisfies Grader: each lesson's k + 1 cards alone; cross-entropy
    of the intruder's place over the cards' -fit at the dojo's
    temperature, baseline ln(k + 1), weighted by the lesson's validity."""

    def grade(
        self,
        bank: HeadBank,
        lessons: LessonBlock,
        embeddings: Tensor,
        batch: BatchArrays,
    ) -> DojoTallies:
        """See Grader: a lesson's k + 1 are its used reads.

        Example:
            >>> OddOneOutGrader().grade(bank, block, embeddings, batch).baselines
        """
        # Each lesson's used reads (dojos of one shape may differ in k)
        units, heads = block_units(embeddings, batch, lessons, _MEAN_POOLING)
        used = lessons.reads != -1
        counts = used.sum(dim=1)

        # -fit over the used cards (an unused zero vector adds nothing to
        # the others' sum, and cosine ignores the mean's scale)
        temperatures = bank.constant_of(TEMPERATURE)[heads][:, None]
        logits = fit_logits(units).float() / temperatures
        logits = torch.where(used | (counts[:, None] == 0), logits, float("-inf"))
        values = torch.nn.functional.cross_entropy(
            logits, lessons.answers.long(), reduction="none"
        )
        weights = lessons.weights.float()
        baselines = torch.log(counts.clamp(min=1).float())
        return tallies_of(
            lessons.head_indices,
            values * weights,
            baselines * weights,
            weights,
            bank.head_count,
        )


def pair_units(
    embeddings: Tensor, batch: BatchArrays, lessons: LessonBlock
) -> PairUnits:
    """A rectangular block's units, flat (the rectangle's gather for the
    pair graders; a ragged layout would build PairUnits from its own).

    Inputs: embeddings (float [C, D]), batch, lessons.
    Output: PairUnits. Side effects: none beyond autograd.
    Exceptions: none.

    Example:
        >>> pair_units(embeddings, batch, block).vectors.shape
        torch.Size([1024, 768])
    """
    count, width = lessons.reads.shape
    vectors, heads = block_units(embeddings, batch, lessons, _MEAN_POOLING)
    reads = lessons.reads.reshape(-1).long()
    places = torch.arange(count * width, device=reads.device)
    unit_lessons = places // width
    is_card = (reads >= 0) & (reads < embeddings.shape[0])
    card_ids = torch.where(is_card, batch.card_ids[torch.where(is_card, reads, 0)], -1)
    scopes = lessons.scope_ids
    return PairUnits(
        vectors=vectors.reshape(count * width, -1),
        lessons=unit_lessons,
        columns=places % width,
        present=(reads != -1) & (lessons.weights[unit_lessons] > 0),
        card_ids=card_ids.long(),
        heads=heads.repeat_interleave(width),
        scopes=(
            torch.zeros_like(unit_lessons)
            if scopes is None
            else scopes.long().repeat_interleave(width)
        ),
        answers=_read_answers(lessons.answers, width),
    )


def _read_answers(answers: Tensor, width: int) -> Tensor:
    """Each read's answer, flat: a block's [N, k, ...] per-read answers
    padded with zeros to [N, width, ...] (k <= width; a scalar answer per
    lesson repeats on each read).

    Private helper - single consumer is pair_units.
    Inputs: answers, width (the block's R). Output: [N R, ...].
    Side effects: none. Exceptions: none.
    """
    count = answers.shape[0]
    if answers.dim() == 1:
        return answers.repeat_interleave(width)
    padded = answers.new_zeros((count, width, *answers.shape[2:]))
    padded[:, : answers.shape[1]] = answers
    return padded.reshape(count * width, *answers.shape[2:])


def _same(values: Tensor) -> Tensor:
    """Every pair's equality. Private helper - consumers are the rules
    and graders. Inputs: values [m]. Output: bool [m, m]. Side effects:
    none. Exceptions: none."""
    return values[:, None] == values[None, :]


def _comparable(units: PairUnits) -> Tensor:
    """Pairs of two present units of one scope, never a unit with itself.

    Private helper - consumers are InfoNceGrader and TeacherKlGrader.
    Inputs: units. Output: bool [m, m]. Side effects: none.
    Exceptions: none.
    """
    present = units.present[:, None] & units.present[None, :]
    itself = torch.eye(units.present.shape[0], dtype=torch.bool, device=present.device)
    return present & _same(units.scopes) & ~itself


def _lesson_tallies(
    lessons: LessonBlock,
    units: PairUnits,
    values: Tensor,
    baselines: Tensor,
    anchors: Tensor,
    bank: HeadBank,
) -> DojoTallies:
    """Per-unit terms summed per lesson (each anchor counted once), then
    tallied by head: a dojo's mean over its anchors.

    Private helper - consumers are InfoNceGrader and TeacherKlGrader.
    Inputs: lessons, units, values, baselines (float [m], 0 off
        anchors), anchors (bool [m]), bank. Output: DojoTallies.
    Side effects: none beyond autograd. Exceptions: none.
    """
    count = lessons.reads.shape[0]
    counted = anchors & units.present

    def per_lesson(terms: Tensor) -> Tensor:
        """terms on counted units, summed into their lessons."""
        kept = torch.where(counted, terms.float(), 0.0)
        return torch.zeros(count, device=kept.device).index_add(0, units.lessons, kept)

    return tallies_of(
        lessons.head_indices,
        per_lesson(values),
        per_lesson(baselines),
        per_lesson(counted.float()),
        bank.head_count,
    )

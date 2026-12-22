"""ContrastiveDrafter: a contrastive dojo's host half on the step planner
(plans/step_planner.md, "Contrastive drafters"), the source's host half
composed with the style's.

An example is one block row (a deck, an anchor), laid out by the style
as R card rows. A TRAIN pass is about as many draws as there are
resident examples (rounded up to whole blocks), uniformly with
replacement, drawn in blocks
of TRAINING_BLOCK_EXAMPLES: block b of pass p in window w draws its
example ids, block rows and layout from place_generator(seed, dojo, w,
p, b). A scoring pass is the caller's generator's permutation of the
resident examples cut at pass_examples, drawn whole when the cursor is
built, so a pass scores each example at most once.

Every example takes R rows, so the drafter's bounds are (1, None): the
planner keeps B_max // R examples. The plan's fixed G (min = max = G)
is exactly this while a step's cost is its rows; a configured or packed
G comes with packed_slots.md. A peek is one segment of the dojo's one
game, example after example, each example's groups as the layout's.
"""

import functools
from typing import Mapping, Sequence

import numpy as np

from src.dojos.resident.contrastive.contrastive_style import (
    ContrastiveDraft,
    ContrastivePassPart,
    ContrastivePeek,
    HostLayout,
)
from src.dojos.resident.contrastive.positive_source import HostPositives
from src.dojos.resident.pass_cursor import (
    PassCursor,
    PassPlan,
    place_generator,
)
from src.dojos.resident.planned_dojo import SCORING_WINDOW, DrafterView
from src.schema.splits import Split
from src.utils.step_planning.candidates import (
    CandidateSegment,
    Candidates,
    ExampleBounds,
)
from src.utils.step_planning.step_limits import StepLimits

# A TRAIN pass's draw block (the odd one out intruders' pool, too)
TRAINING_BLOCK_EXAMPLES = 4096

CONTRASTIVE_BOUNDS = ExampleBounds(1, None)

ContrastiveCursor = PassCursor[ContrastivePassPart, ContrastivePeek]


class ContrastiveDrafter:
    """Satisfies StepDrafter[ContrastivePeek, ContrastiveDraft]."""

    def __init__(
        self,
        name: str,
        positives: HostPositives,
        layout: HostLayout,
        chains: Mapping[Split, int],
        seed: int,
    ) -> None:
        """Inputs: name (the dojo's: keys its passes), positives (the
            source's host half), layout (the style's, for its k), chains
            (each split's chain-table entry for the source's game), seed
            (the run's).
        Output: none. Side effects: none.
        Exceptions: ValueError for a split without a chain entry.

        Example:
            >>> ContrastiveDrafter("decks.mtg", host, layout, chains, 0)
        """
        missing = [split for split in Split if split not in chains]
        if missing:
            raise ValueError(
                f"dojo {name!r} has no chain entry on "
                f"{', '.join(split.value for split in missing)}"
            )
        self._name = name
        self._positives = positives
        self._layout = layout
        self._chains = dict(chains)
        self._seed = seed

    @property
    def bounds(self) -> ExampleBounds:
        """See StepDrafter: (1, None).

        Example:
            >>> drafter.bounds
            ExampleBounds(min_examples=1, max_examples=None)
        """
        return CONTRASTIVE_BOUNDS

    @property
    def min_rows_per_example(self) -> int:
        """See StepDrafter: R.

        Example:
            >>> drafter.min_rows_per_example
            2
        """
        return self._layout.rows_per_example

    @property
    def max_rows_per_example(self) -> int:
        """See StepDrafter: R.

        Example:
            >>> drafter.max_rows_per_example
            2
        """
        return self._layout.rows_per_example

    def training_cursor(self, view: DrafterView, window: int) -> ContrastiveCursor:
        """See StepDrafter: endless passes of blocks, keyed by place.

        Example:
            >>> drafter.training_cursor(dojo.drafter_view(), 0).peek(512)
        """
        count = self._positives.example_count(Split.TRAIN)
        resident = view.ids_of(Split.TRAIN, count)
        if not len(resident):
            raise ValueError(f"dojo {self._name!r} has no TRAIN example to train on")

        # Each block a pure function of its place
        blocks = -(-len(resident) // TRAINING_BLOCK_EXAMPLES)
        plan = PassPlan(
            blocks * TRAINING_BLOCK_EXAMPLES,
            TRAINING_BLOCK_EXAMPLES,
            functools.partial(self._training_block, resident),
        )
        candidates_of = functools.partial(self.candidates_of, Split.TRAIN)
        return PassCursor(plan, window, candidates_of, ends=False)

    def scoring_pass(
        self,
        view: DrafterView,
        split: Split,
        pass_examples: int,
        generator: np.random.Generator,
    ) -> ContrastiveCursor:
        """See StepDrafter: the permutation's first pass_examples
        examples, laid out at once from generator.

        Example:
            >>> drafter.scoring_pass(view, Split.VALIDATION, 500, rng)
        """
        count = self._positives.example_count(split)
        ids = view.scoring_ids(split, count, pass_examples, generator)

        # The whole pass, drawn now: one block
        plan = PassPlan.whole(self._laid_out(split, ids, generator))
        candidates_of = functools.partial(self.candidates_of, split)
        return PassCursor(plan, SCORING_WINDOW, candidates_of, ends=True)

    def write_task(
        self, candidates: Candidates[ContrastivePeek], kept: int, limits: StepLimits
    ) -> ContrastiveDraft:
        """See StepDrafter: the first kept examples' order.

        Example:
            >>> drafter.write_task(candidates, 512, limits).order.example_count
            512
        """
        peek = candidates.draw
        if not isinstance(peek, ContrastivePeek):
            raise ValueError(
                f"candidates of {type(peek).__name__}, not a contrastive peek"
            )
        return ContrastiveDraft(
            peek.split, peek.order.sliced(0, kept), limits.max_cards
        )

    def candidates_of(
        self, split: Split, parts: Sequence[ContrastivePassPart]
    ) -> Candidates[ContrastivePeek]:
        """parts' examples as one segment of the game, each example R rows
        in the layout's groups (no row absent; copies 1).

        Consumers are the cursors (bound to split).
        Inputs: split, parts (a peek's slices, at least one).
        Output: Candidates. Side effects: none. Exceptions: none.
        """
        order = ContrastivePassPart.joined(parts)
        count, width = order.rows.shape
        segment = CandidateSegment(
            game=self._positives.game,
            rows=order.rows.reshape(-1).astype(np.int64),
            absent=np.zeros(count * width, dtype=bool),
            example_offsets=np.arange(count + 1, dtype=np.int64) * width,
            group_sizes=np.tile(
                np.array(self._layout.group_sizes, dtype=np.int64), count
            ),
            copies=None,
            chain_index=self._chains[split],
        )
        return Candidates((segment,), CONTRASTIVE_BOUNDS, ContrastivePeek(split, order))

    def _training_block(
        self, resident: np.ndarray, window: int, pass_index: int, block_index: int
    ) -> ContrastivePassPart:
        """One TRAIN block: its ids uniformly with replacement from
        resident, then their block rows and layout, all from the place's
        generator.

        Private helper - single consumer is the training PassPlan.
        Inputs: resident (TRAIN's ids), window, pass_index, block_index.
        Output: ContrastivePassPart. Side effects: none (a pure function of
        its place). Exceptions: none.
        """
        generator = place_generator(
            self._seed, self._name, window, pass_index, block_index
        )
        picks = generator.integers(0, len(resident), TRAINING_BLOCK_EXAMPLES)
        return self._laid_out(Split.TRAIN, resident[picks], generator)

    def _laid_out(
        self, split: Split, ids: np.ndarray, generator: np.random.Generator
    ) -> ContrastivePassPart:
        """ids' block rows from the source, laid out by the style.

        Private helper - consumers are scoring_pass and _training_block.
        Inputs: split, ids, generator. Output: ContrastivePassPart.
        Side effects: advances generator. Exceptions: none.
        """
        block = self._positives.block_of(split, ids, generator)
        return self._layout.laid_out(block, ids, generator)

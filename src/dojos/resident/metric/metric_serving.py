"""MetricCardServer: a single-card metric dojo serving from a step's
cards (`../card_examples.py`). Its TRAIN examples are indexed by their
card's code; a served example's lesson reads the step card and answers
the example's TRAIN label (S1), as a drawn one does.
"""

import numpy as np

from src.dojos.resident.card_examples import CardExampleIndex, ServedPicks
from src.dojos.resident.head_shapes import HeadShape
from src.dojos.resident.metric.metric_lessons import label_answers
from src.dojos.resident.planned_dojo import DrafterView
from src.dojos.tensor_tables.input_tables import CardInputTable
from src.dojos.tensor_tables.split_tables import SplitTables
from src.schema.splits import Split
from src.utils.step_planning.card_codes import ABSENT_CODE, card_codes
from src.utils.step_planning.step_builder import LessonRows
from src.utils.step_planning.step_input import StepShape


class MetricCardServer:
    """Satisfies CardServer: one single-card metric dojo's."""

    def __init__(
        self, head_shape: HeadShape, tables: SplitTables, input_name: str
    ) -> None:
        """Inputs: head_shape (the dojo's), tables (its host tables),
            input_name (its single card input).
        Output: none. Side effects: none.
        Exceptions: ValueError when TRAIN's input is not a card column.

        Example:
            >>> server = dojo.card_server()
        """
        cards = tables.splits[Split.TRAIN].inputs[input_name]
        if not isinstance(cards, CardInputTable):
            raise ValueError(
                f"serving reads one card per example; {input_name!r} is {cards.KIND}"
            )
        self._head_shape = head_shape
        self._tables = tables
        self._cards = cards

    @property
    def head_shape(self) -> HeadShape:
        """See CardServer. Inputs: none. Output: HeadShape. Side effects:
        none. Exceptions: none."""
        return self._head_shape

    def card_index(self, view: DrafterView) -> CardExampleIndex:
        """See CardServer: view's resident TRAIN ids by their card's code
        ((game index << 32) | row, the game from TRAIN's game ranges).

        Example:
            >>> server.card_index(dojo.drafter_view()).codes.shape
        """
        table = self._tables.splits[Split.TRAIN]
        ids = view.ids_of(Split.TRAIN, table.count)
        rows = self._cards.card_rows[ids].astype(np.int64)

        # Each id's game, from the table's game ranges, then its code
        codes = np.full(len(ids), ABSENT_CODE, dtype=np.int64)
        for game, (start, stop) in table.game_ranges.items():
            mine = (ids >= start) & (ids < stop) & (rows >= 0)
            codes[mine] = card_codes(game, rows[mine])
        return CardExampleIndex.of(codes, ids)

    def served_lessons(
        self, picks: ServedPicks, step: StepShape, head_index: int
    ) -> LessonRows:
        """See CardServer: reads [the card, -1...], answers TRAIN's labels
        of the picks (NaN where a masked vector is unobserved), weight 1.

        Example:
            >>> rows = server.served_lessons(picks, builder.shape, 2)
        """
        width = step.lessons[self._head_shape.name].reads
        reads = np.full((picks.count, width), -1, dtype=np.int32)
        reads[:, 0] = picks.card_indices
        result = LessonRows(
            head_indices=np.full(picks.count, head_index, dtype=np.int32),
            reads=reads,
            weights=np.ones(picks.count, dtype=np.float32),
            answers=label_answers(self._tables, Split.TRAIN, picks.example_ids),
            scope_ids=None,
        )
        return result

"""Group training examples into batches that respect a BatchBudget.

A padded batch holds rows x longest-row slots, and every slot costs
memory in the attention stack, real or padding. So a group is charged its
padded cost, not its summed cost: an outlier deck cannot pull a crowd of
small decks into one huge padded batch.

A row is one example for single-card and multi-card inputs. For a
multi-group input (a list of card lists) every group is its own row: the
encoder pads every group in the batch to the longest group, so a batch of
deck pairs holds (examples x groups) x longest group slots.
"""

from typing import Iterable, Iterator, List, Sequence

from src.dojos.dojo import BatchBudget
from src.schema.card import GenericCard
from src.schema.type_hints import LabelT, TrainingDatum, TrainingInput, iter_cards


def padded_cost(example_costs: Sequence[int]) -> int:
    """What a batch of these examples costs once padded to the longest.

    Inputs: example_costs, one cost per example (each the summed
        budget.cost_of over its cards).
    Output: len(example_costs) * max(example_costs); 0 for no examples.
    Side effects: none. Exceptions: none.

    Example:
        >>> padded_cost([60, 600, 60])
        1800
    """
    return len(example_costs) * max(example_costs, default=0)


def example_rows(x: TrainingInput, budget: BatchBudget) -> tuple[int, int]:
    """How many padded rows one example adds to a batch, and its longest.

    Inputs: x, one example's input; budget (for cost_of).
    Output: (rows, longest row's summed cost_of). A single card or a card
        list is one row; a multi-group input (a list of card lists) is one
        row per group, an empty group costing 0.
    Side effects: none. Exceptions: none.

    Example:
        >>> example_rows([[a, b, c], [d]], BatchBudget(10, lambda card: 1))
        (2, 3)
    """
    if isinstance(x, GenericCard) or not any(isinstance(e, list) for e in x):
        return 1, sum(budget.cost_of(card) for card in iter_cards(x))
    group_costs = [sum(budget.cost_of(card) for card in iter_cards(g)) for g in x]
    return len(group_costs), max(group_costs, default=0)


def group_by_budget(
    data: Iterable[TrainingDatum[LabelT]], budget: BatchBudget
) -> Iterator[List[TrainingDatum[LabelT]]]:
    """Greedily pack consecutive examples into groups within a padded budget.

    The grouping depends on the order of the examples; the bound holds in
    every order. An outlier first makes its group small; an outlier that
    would push a group over closes it and starts the next one.
    Inputs:
        data: examples in the order they should be batched.
        budget: bounds each group's padded cost: its total rows (see
            example_rows; one per example unless multi-group) times its
            longest row's cost.
    Output: iterator of non-empty example lists, order preserved; each
        group's padded cost is at most budget.max_cost.
    Side effects: none.
    Exceptions: ValueError if a single example alone costs more than
        budget.max_cost (the budget cannot be honored at all).

    Example:
        >>> # unit card cost; examples of 2, 2, 1, 5 and 1 cards, budget 6
        >>> [len(g) for g in group_by_budget(data, BatchBudget(6, lambda c: 1))]
        [3, 1, 1]  # 3 x 2 = 6; then 5 alone (2 x 5 > 6); then 1
    """
    group: List[TrainingDatum[LabelT]] = []
    group_rows, group_longest = 0, 0
    for datum in data:
        # Validate: one example alone must fit
        rows, longest = example_rows(datum[0], budget)
        if rows * longest > budget.max_cost:
            raise ValueError(
                f"One example costs {rows * longest} ({rows} rows x {longest}), "
                f"more than the batch budget {budget.max_cost}"
            )
        # Close the group before its padded cost would go over: the group's
        # rows plus this example's, every one charged the longest row
        if (
            group
            and (group_rows + rows) * max(group_longest, longest) > budget.max_cost
        ):
            yield group
            group_rows, group_longest, group = 0, 0, []
        group.append(datum)
        group_rows += rows
        group_longest = max(group_longest, longest)
    if group:
        yield group

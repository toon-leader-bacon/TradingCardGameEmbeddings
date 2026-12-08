"""MetricRecipe (a declaration and the example shape it is read through:
data, fixed in code) and MetricKnobs (a metric dojo's config knobs)."""

from dataclasses import dataclass

from src.dojos.resident.metric.example_shapes import ExampleShape
from src.dojos.resident.metric.metric_reductions import PoolingKind
from src.dojos.tensor_tables.metric_declaration import MetricDeclaration

# The task MLP's hidden width when the config sets none
DEFAULT_HIDDEN = 256


@dataclass(frozen=True)
class MetricRecipe:
    """A declaration and its example shape (the shape fits it, checked)."""

    declaration: MetricDeclaration
    shape: ExampleShape

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError as shape.require_fits."""
        self.shape.require_fits(self.declaration)


@dataclass(frozen=True)
class MetricKnobs:
    """A metric dojo's config knobs.

    hidden: the task MLP's hidden width (>= 1). pooling: how units pool.
    game_balanced: TRAIN draws a game uniformly first (else examples
    uniformly).
    """

    hidden: int = DEFAULT_HIDDEN
    pooling: PoolingKind = PoolingKind.MEAN
    game_balanced: bool = True

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError for hidden < 1."""
        if self.hidden < 1:
            raise ValueError(f"hidden must be >= 1, got {self.hidden}")

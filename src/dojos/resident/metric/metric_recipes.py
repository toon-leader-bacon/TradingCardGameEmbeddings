"""MetricRecipe (a declaration, the example shape it is read through and
the card fields its label is read from: data, fixed in code) and
MetricKnobs (a metric dojo's config knobs)."""

from dataclasses import dataclass

from src.dojos.resident.metric.example_shapes import ExampleShape
from src.dojos.resident.metric.masked_fields import MaskedFields
from src.dojos.resident.metric.metric_reductions import PoolingKind
from src.dojos.tensor_tables.metric_declaration import MetricDeclaration
from src.utils.chunk_inputs.chunk_mod_building import ChunkModSpec

# The task MLP's hidden width when the config sets none
DEFAULT_HIDDEN = 256


@dataclass(frozen=True)
class MetricRecipe:
    """A declaration and its example shape (the shape fits it, checked).

    masked: the fields its label is read from, masked on every split
    (None: the label is not on the card).
    """

    declaration: MetricDeclaration
    shape: ExampleShape
    masked: MaskedFields | None = None

    def __post_init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError as shape.require_fits."""
        self.shape.require_fits(self.declaration)

    def task_specs(self) -> tuple[ChunkModSpec, ...]:
        """Its task chain: the masked fields' (none without).

        Inputs: none. Output: tuple of ChunkModSpec. Side effects: none.
        Exceptions: none.

        Example:
            >>> MetricRecipe(declaration, SingleCardShape("card")).task_specs()
            ()
        """
        return () if self.masked is None else self.masked.task_specs()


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

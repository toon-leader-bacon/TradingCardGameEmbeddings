"""Recipe families: one factory per family of metrics whose files share a
schema, so porting a metric is one line naming its class. Each family
mirrors one object-path wrapper base (src/dojos/generic/
paired_metric_dojos.py, src/dojos/seventeenlands/sliced_dojos.py), reads
the same columns its data constructor read, and takes the metric class
itself, so a label's kind and values come from the class, never a
second spelling.

- masked_class_recipe, masked_regression_recipe,
  masked_multi_label_recipe: a card (nocab_uuid), its field and the
  fields that give it away masked -> the field (one of LABEL_VALUES, a
  number, a subset of LABEL_VALUES); split by card tier.
- card_label_recipe: a card, maybe with fields masked -> any label;
  card_average_recipe: a card -> LABEL_COLUMN (a number); card tier.
- deck_label_recipe, deck_class_recipe: a deck (deck_uuid) ->
  LABEL_COLUMN (a number or a bool; one of LABEL_VALUES); split by deck.
- deck_card_mask_recipe: a deck less its target card -> the target's
  label; split by the target's tier.
- held_out_deck_card_recipe: a deck less its target, and candidates ->
  which candidate is the target (options against the deck); split by
  the candidates' tier.

A recipe's name is "<game>.<metric>" (the metric: its file's stem;
17lands: OUTPUT_STEM), unique where stems repeat across games. A binary
label is an arrow bool column read as the class values ("false",
"true"). A nested masked path masks its whole top-level field (the field
chunker), so such recipes mask more than the object path did.
"""

from enum import StrEnum
from pathlib import Path
from typing import ClassVar, NamedTuple, Protocol, Sequence

from src.data_refinement.metrics.seventeenlands.data_slice import SeventeenLandsSlice
from src.data_refinement.metrics.seventeenlands.slice_file import (
    SeventeenLandsSliceFile,
)
from src.data_refinement.metrics.seventeenlands.sliced_metric import SlicedMetricClass
from src.dojos.resident.metric.example_shapes import (
    DeckShape,
    OptionsShape,
    SingleCardShape,
)
from src.dojos.resident.metric.masked_fields import MaskedFields
from src.dojos.resident.metric.metric_recipes import MetricRecipe
from src.dojos.tensor_tables.columns import (
    ByCardTier,
    ByDeck,
    CardColumn,
    CardListColumn,
    ClassLabel,
    DeckColumn,
    DropCard,
    DropExample,
    FloatLabel,
    InputColumn,
    LabelColumn,
    MultiHotLabel,
    PickIndexLabel,
    Placeholder,
)
from src.dojos.tensor_tables.metric_declaration import (
    MetricDeclaration,
    MetricSourceSpec,
)
from src.schema.card_factory import FieldPath
from src.schema.game_id import GameId

# An arrow bool column's values as text
BINARY_VALUES = ("false", "true")


class DeckLabelKind(StrEnum):
    """A deck metric's LABEL_COLUMN without a vocabulary: a number or a
    bool (one with LABEL_VALUES: deck_class_recipe)."""

    NUMBER = "number"
    BINARY = "binary"


class GameFileMetricClass(Protocol):
    """A metric class of one game that writes one file."""

    SOURCE_GAME: ClassVar[GameId]
    DEFAULT_OUTPUT_PATH: ClassVar[Path]


class MaskedFieldMetricClass(GameFileMetricClass, Protocol):
    """A masked-field metric class: nocab_uuid and label columns."""

    MASKED_FIELD: ClassVar[list[str]]


class VocabularyMaskedFieldMetricClass(MaskedFieldMetricClass, Protocol):
    """A masked-field metric class whose label is drawn from LABEL_VALUES
    (one value, or a subset)."""

    LABEL_VALUES: ClassVar[tuple[str, ...]]


class VocabularyGameFileMetricClass(GameFileMetricClass, Protocol):
    """A one-game, one-file metric class with LABEL_VALUES."""

    LABEL_VALUES: ClassVar[tuple[str, ...]]


class LabelColumnMetricClass(Protocol):
    """A metric class with a named label column."""

    LABEL_COLUMN: ClassVar[str]


class VocabularyLabelColumnMetricClass(LabelColumnMetricClass, Protocol):
    """A label column drawn from LABEL_VALUES."""

    LABEL_VALUES: ClassVar[tuple[str, ...]]


class OutputFileMetricClass(Protocol):
    """A metric class that writes one file."""

    DEFAULT_OUTPUT_PATH: ClassVar[Path]


class MetricFile(NamedTuple):
    """A metric's file and its name in recipe names."""

    path: Path
    name: str


def file_of(metric: type[OutputFileMetricClass]) -> MetricFile:
    """metric's DEFAULT_OUTPUT_PATH, named its stem.

    Inputs: metric (class). Output: MetricFile. Side effects: none.
    Exceptions: none.

    Example:
        >>> file_of(CardWinRateMetric).name
        'card_win_rate'
    """
    path = metric.DEFAULT_OUTPUT_PATH
    return MetricFile(path, path.stem)


def seventeenlands_file_of(metric: SlicedMetricClass) -> MetricFile:
    """A 17lands metric's all-data slice file (built or not; the 17lands
    refinement builds it), named its OUTPUT_STEM. The object path's
    data_slice knob (a subset of sets or formats) is not offered.

    Inputs: metric (class). Output: MetricFile. Side effects: none.
    Exceptions: TypeError as SeventeenLandsSliceFile.

    Example:
        >>> seventeenlands_file_of(DrawnWinRateMetric).name
        'drawn_win_rate'
    """
    path = SeventeenLandsSliceFile(metric).path_for(SeventeenLandsSlice())
    return MetricFile(path, metric.OUTPUT_STEM)


def masked_class_recipe(
    metric: type[VocabularyMaskedFieldMetricClass],
    extra_paths: Sequence[FieldPath] = (),
) -> MetricRecipe:
    """A card, its field masked -> one of LABEL_VALUES.

    Inputs: metric (class); extra_paths (FieldPaths: other fields that
        give the label away; a top-level key is a one-step path).
    Output: MetricRecipe named "<game>.<file stem>". Side effects: none.
    Exceptions: ValueError as MaskedFields.of_paths.

    Example:
        >>> masked_class_recipe(RarityMaskMetric).declaration.name
        'mtg.rarity_mask'
    """
    return _masked_field_recipe(
        metric, ClassLabel("label", metric.LABEL_VALUES), extra_paths
    )


def masked_regression_recipe(
    metric: type[MaskedFieldMetricClass], extra_paths: Sequence[FieldPath] = ()
) -> MetricRecipe:
    """A card, its field masked -> the field's number.

    Inputs and exceptions: as masked_class_recipe. Output: MetricRecipe.
    Side effects: none.

    Example:
        >>> masked_regression_recipe(HpRegressionMetric).declaration.label
        FloatLabel(column='label')
    """
    return _masked_field_recipe(metric, FloatLabel("label"), extra_paths)


def masked_multi_label_recipe(
    metric: type[VocabularyMaskedFieldMetricClass],
    extra_paths: Sequence[FieldPath] = (),
) -> MetricRecipe:
    """A card, its field masked -> which of LABEL_VALUES it holds.

    Inputs and exceptions: as masked_class_recipe. Output: MetricRecipe.
    Side effects: none.

    Example:
        >>> masked_multi_label_recipe(ColorsMaskMetric, [("mana_cost",)]).masked
    """
    return _masked_field_recipe(
        metric, MultiHotLabel("label", metric.LABEL_VALUES), extra_paths
    )


def card_average_recipe(
    metric: type[LabelColumnMetricClass], game: GameId, file: MetricFile
) -> MetricRecipe:
    """A card -> its LABEL_COLUMN (a per-card number).

    Inputs: metric (class); game (GameId: the file's); file (MetricFile:
        file_of, or seventeenlands_file_of).
    Output: MetricRecipe. Side effects: none. Exceptions: none.

    Example:
        >>> card_average_recipe(M, GameId.SLAY_THE_SPIRE_2, file_of(M)).declaration.name
        'slay_the_spire_2.card_win_rate'
    """
    return card_label_recipe(game, file, FloatLabel(metric.LABEL_COLUMN))


def card_label_recipe(
    game: GameId,
    file: MetricFile,
    label: LabelColumn,
    masked: MaskedFields | None = None,
) -> MetricRecipe:
    """A card (nocab_uuid) -> label; split by its tier. The single-card
    factory the other card families build on.

    Inputs: game, file (MetricFile), label, masked (None: nothing on the
        card gives the label away).
    Output: MetricRecipe "<game>.<file name>". Side effects: none.
    Exceptions: none.

    Example:
        >>> card_label_recipe(GameId.DOMINION, file_of(SetMaskMetric), FloatLabel("x")).masked
    """
    declaration = MetricDeclaration(
        recipe_name(game, file.name),
        MetricSourceSpec(file.path, game),
        (_card_input("nocab_uuid"),),
        label,
        ByCardTier(),
        "card",
    )
    return MetricRecipe(declaration, SingleCardShape("card"), masked)


def deck_label_recipe(
    metric: type[LabelColumnMetricClass],
    game: GameId,
    file: MetricFile,
    kind: DeckLabelKind,
) -> MetricRecipe:
    """A deck (its every entry; hidden ones as the Unknown row) -> its
    LABEL_COLUMN, a number or a bool.

    Inputs: metric (class); game (GameId); file (MetricFile, as
        card_average_recipe); kind (DeckLabelKind).
    Output: MetricRecipe. Side effects: none. Exceptions: none.

    Example:
        >>> deck_label_recipe(M, GameId.GWENT, file_of(M), DeckLabelKind.NUMBER).shape
        DeckShape(input='deck')
    """
    column = metric.LABEL_COLUMN
    label: LabelColumn
    if kind is DeckLabelKind.NUMBER:
        label = FloatLabel(column)
    else:
        label = ClassLabel(column, BINARY_VALUES)
    return _deck_label_recipe(game, file, label)


def deck_class_recipe(
    metric: type[VocabularyLabelColumnMetricClass], game: GameId, file: MetricFile
) -> MetricRecipe:
    """A deck -> its LABEL_COLUMN, one of LABEL_VALUES.

    Inputs: as deck_label_recipe, without kind. Output: MetricRecipe.
    Side effects: none. Exceptions: as ClassLabel (no values).

    Example:
        >>> deck_class_recipe(KilledByMetric, GameId.SLAY_THE_SPIRE_2, file_of(KilledByMetric))
    """
    return _deck_label_recipe(
        game, file, ClassLabel(metric.LABEL_COLUMN, metric.LABEL_VALUES)
    )


def deck_card_mask_recipe(metric: type[VocabularyGameFileMetricClass]) -> MetricRecipe:
    """A deck without its target card -> the label (one of LABEL_VALUES)
    of the card it lost; split by the target's tier.

    Where the label names the target itself (a hero, a leader), a
    VALIDATION or TEST target's class never occurs on TRAIN, so such a
    recipe cannot learn its held-out examples (not registered for that
    reason; plans/resident_metric_followups.md).

    Inputs: metric (class). Output: MetricRecipe. Side effects: none.
    Exceptions: as ClassLabel (no values).

    Example:
        >>> deck_card_mask_recipe(LeaderMaskedFromDeckMetric).declaration.anchor
        'target'
    """
    game, path = metric.SOURCE_GAME, metric.DEFAULT_OUTPUT_PATH
    declaration = MetricDeclaration(
        recipe_name(game, path.stem),
        MetricSourceSpec(path, game),
        (
            _deck_input("deck_uuid", excluding="target"),
            InputColumn("target", CardColumn("target_card_uuid"), DropExample()),
        ),
        ClassLabel("label", metric.LABEL_VALUES),
        ByCardTier(),
        "target",
    )
    return MetricRecipe(declaration, DeckShape("deck"))


def held_out_deck_card_recipe(metric: type[GameFileMetricClass]) -> MetricRecipe:
    """A deck without its target card, and candidates (the target and
    decoys) -> which candidate it lost.

    Split by the candidates' tier (the object path grouped by deck): the
    target is the example's subject, and a deck's VALIDATION or TEST
    target is only ever an Unknown row of that deck on TRAIN, so no
    TRAIN input shows it.

    Inputs: metric (class). Output: MetricRecipe. Side effects: none.
    Exceptions: none.

    Example:
        >>> held_out_deck_card_recipe(MtgHeldOutCardMetric).declaration.label.options
        'candidates'
    """
    game, path = metric.SOURCE_GAME, metric.DEFAULT_OUTPUT_PATH
    declaration = MetricDeclaration(
        recipe_name(game, path.stem),
        MetricSourceSpec(path, game),
        (
            _deck_input("deck_uuid", excluding="target"),
            InputColumn("target", CardColumn("target_card_uuid"), DropExample()),
            InputColumn("candidates", CardListColumn("candidate_uuids"), DropCard()),
        ),
        PickIndexLabel("target_card_uuid", "candidates"),
        ByCardTier(),
        "candidates",
    )
    return MetricRecipe(declaration, OptionsShape("candidates", "deck"))


def recipe_name(game: GameId, metric: str) -> str:
    """A recipe's name: "<game>.<metric>".

    Inputs: game (GameId), metric (str: its file's stem). Output: str.
    Side effects: none. Exceptions: none.

    Example:
        >>> recipe_name(GameId.MTG, "rarity_mask")
        'mtg.rarity_mask'
    """
    return f"{game.value}.{metric}"


def _masked_field_recipe(
    metric: type[MaskedFieldMetricClass],
    label: LabelColumn,
    extra_paths: Sequence[FieldPath],
) -> MetricRecipe:
    """A card with MASKED_FIELD[-1] and extra_paths masked on every
    split -> label (read from the "label" column).

    Private helper - callers are the three masked-field factories.
    Inputs: metric, label, extra_paths. Output: MetricRecipe.
    Side effects: none. Exceptions: as MaskedFields.of_paths.
    """
    game = metric.SOURCE_GAME
    masked = MaskedFields.of_paths({game: [(metric.MASKED_FIELD[-1],), *extra_paths]})
    return card_label_recipe(game, file_of(metric), label, masked)


def _deck_label_recipe(
    game: GameId, file: MetricFile, label: LabelColumn
) -> MetricRecipe:
    """A deck (deck_uuid) -> label; split by deck.

    Private helper - callers are deck_label_recipe and deck_class_recipe.
    Inputs: game, file, label. Output: MetricRecipe. Side effects: none.
    Exceptions: none.
    """
    declaration = MetricDeclaration(
        recipe_name(game, file.name),
        MetricSourceSpec(file.path, game),
        (_deck_input("deck_uuid"),),
        label,
        ByDeck("deck"),
        None,
    )
    return MetricRecipe(declaration, DeckShape("deck"))


def _card_input(column: str) -> InputColumn:
    """The input "card": column's card, dropping the example when unusable.

    Private helper - callers are the single-card factories.
    Inputs: column. Output: InputColumn. Side effects: none.
    Exceptions: none.
    """
    return InputColumn("card", CardColumn(column), DropExample())


def _deck_input(column: str, excluding: str | None = None) -> InputColumn:
    """The input "deck": column's deck (every entry; hidden ones as the
    Unknown row), less the excluding input's card.

    Private helper - callers are the deck factories.
    Inputs: column, excluding. Output: InputColumn. Side effects: none.
    Exceptions: none.
    """
    return InputColumn("deck", DeckColumn(column, excluding=excluding), Placeholder())

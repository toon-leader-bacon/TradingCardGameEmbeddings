"""ScoringSpec: the resident config's optional `evaluation:` block, which
turns on per-round scoring and the run's `best/` checkpoint.

```yaml
evaluation:
  decks_per_game: 512
  min_cards: 4
  seed: 0
  labels:                      # optional; per game, metric parquets
    - game: hearthstone
      grouping: class
      parquets: [data/metrics/hearthstonejson/class_mask.parquet]
  selection: mean.deck_auc.heldout_anchor   # higher is better
```

Every TEST-tier held-out game (holdout.held_out_games) is scored too,
outside mean.*; labels and selection may name it.
"""

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Collection, Mapping

from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec
from src.evaluation.device_scoring.deck_auc import DeckAucView
from src.evaluation.device_scoring.game_scores import (
    MEAN_PREFIX,
    SelectionScalar,
    deck_auc_name,
    selectable_scalar_names,
)
from src.schema.game_id import GameId
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.common.config_parsing.holdout_parsing import parse_game
from src.training.resident_training.game_scoring import LabelSource

# Deck AUC views with no rows for a fully held-out game (no TRAIN-tier
# cards, no TRAIN decks): never a value, so never its selection
_EMPTY_HELD_OUT_SCALARS = frozenset(
    deck_auc_name(view) for view in (DeckAucView.TRAIN_TIER, DeckAucView.PLAYED)
)


@dataclass(frozen=True)
class ScoringSpec:
    """What a run scores every round, and what picks its best checkpoint.

    decks: how each scored game's TEST decks are sampled.
    labels: label sources, each for a scored game.
    selection: the scalar `best/` maximises, written "mean.<scalar>"
        (the macro mean over the trained games) or "<game>.<scalar>" (one
        scored game), parsed once.
    scored_held_out_deck_boxes: the TEST-tier held-out games the run
        scores every round (the only owner of that list), each with the
        deck box its TEST decks come from; a read-only mapping in GameId
        value order. Scored, never averaged into mean.*. Not the
        holdout's full held-out set: VALIDATION-tier games are never here.

    Inputs: none (data holder). Output: n/a.
    Side effects: owns a read-only copy of scored_held_out_deck_boxes.
    Exceptions: ValueError if two label sources share a (game, grouping).
    """

    decks: EvaluationDeckSpec
    labels: tuple[LabelSource, ...]
    selection: SelectionScalar
    scored_held_out_deck_boxes: Mapping[GameId, Path]

    def __post_init__(self) -> None:
        keys = [(source.game, source.grouping) for source in self.labels]
        if len(set(keys)) != len(keys):
            raise ValueError(f"evaluation labels repeat a (game, grouping): {keys}")
        boxes = self.scored_held_out_deck_boxes
        owned = {game: boxes[game] for game in sorted(boxes, key=lambda g: g.value)}
        object.__setattr__(self, "scored_held_out_deck_boxes", MappingProxyType(owned))

    @property
    def scored_held_out_games(self) -> tuple[GameId, ...]:
        """The scored held-out games (scored_held_out_deck_boxes' keys, in
        its order): scored every round, never in mean.*.
        Inputs: none. Output: tuple. Side effects: none. Exceptions: none.

        Example:
            >>> config.scoring.scored_held_out_games
            (<GameId.GUNDAM: 'gundam'>,)
        """
        return tuple(self.scored_held_out_deck_boxes)


def parse_scoring_spec(
    section: ConfigSection,
    trained_games: Collection[GameId],
    scored_held_out_deck_boxes: Mapping[GameId, Path],
) -> ScoringSpec:
    """The `evaluation:` block as a ScoringSpec, every name checked.

    Inputs: section (the block), trained_games (the games the run's
        sources train), scored_held_out_deck_boxes (the TEST-tier held-out
        games to score, with their deck boxes; parse_resident_config
        derives it from the holdout).
    Output: ScoringSpec.
    Side effects: none.
    Exceptions: ValueError naming the location for a bad or unknown key,
        a label game neither trained nor a scored held-out game, or a
        selection that is not "mean." or "<scored game>." followed by a
        selectable_scalar_names name for the configured groupings (for a
        held-out game, not deck_auc.train_tier or deck_auc.played, which
        it never has).

    Example:
        >>> spec = parse_scoring_spec(section, config.games, {GameId.GUNDAM: box})
        >>> spec.selection.name
        'mean.deck_auc.heldout_anchor'
    """
    scored_held_out = frozenset(scored_held_out_deck_boxes)
    scored = (*trained_games, *scored_held_out_deck_boxes)

    # The deck sample and the label sources (scored games only)
    decks = parse_evaluation_deck_spec(section)
    labels = tuple(
        parse_label_source(
            entry, scored, "is neither trained nor a scored held-out game"
        )
        for entry in section.optional_section_list("labels")
    )

    # The selection scalar: mean.* (trained games) or any scored game's
    selection = _selection_of(section, labels, trained_games, scored_held_out)
    section.reject_unread_keys()
    return ScoringSpec(decks, labels, selection, scored_held_out_deck_boxes)


def parse_evaluation_deck_spec(section: ConfigSection) -> EvaluationDeckSpec:
    """The deck sample keys of a scoring block: decks_per_game (required),
    seed (default 0), min_cards (default 4). Shared by the trainer's
    `evaluation:` block and scripts/score_encoders.py.

    Inputs: section (reads those keys only). Output: EvaluationDeckSpec.
    Side effects: marks the keys read.
    Exceptions: ValueError for a missing or bad value.

    Example:
        >>> parse_evaluation_deck_spec(section).count
        512
    """
    return EvaluationDeckSpec(
        count=section.required("decks_per_game", int),
        seed=section.optional("seed", int, 0),
        min_cards=section.optional("min_cards", int, 4),
    )


def parse_label_source(
    entry: ConfigSection, allowed_games: Collection[GameId], refusal: str
) -> LabelSource:
    """One `labels:` item ({game, grouping, parquets}), its game one of
    allowed_games. Shared by the trainer's `evaluation:` block (trained
    and scored held-out games) and scripts/score_encoders.py (its listed
    games).

    Inputs: entry, allowed_games, refusal (why another game is refused,
        e.g. "no source trains").
    Output: LabelSource. Side effects: none.
    Exceptions: ValueError for an unknown game, one not allowed, or a bad
        or unknown key.

    Example:
        >>> parse_label_source(entry, config.games, "no source trains").grouping
        'class'
    """
    game = parse_game(entry.required("game", str), entry.location_of("game"))
    if game not in allowed_games:
        raise ValueError(
            f"{entry.location_of('game')} is {game.value}, which {refusal}"
        )
    parquets = tuple(Path(path) for path in entry.required_str_list("parquets"))
    result = LabelSource(game, entry.required("grouping", str), parquets)
    entry.reject_unread_keys()
    return result


def _selection_of(
    section: ConfigSection,
    labels: tuple[LabelSource, ...],
    trained_games: Collection[GameId],
    scored_held_out_games: frozenset[GameId],
) -> SelectionScalar:
    """Private helper - single consumer is parse_scoring_spec. The
    `selection:` text as a SelectionScalar: MEAN_PREFIX or "<scored
    game>." followed by a selectable_scalar_names name for the configured
    groupings (mean.*: the trained games' groupings, since the means are
    over trained games only; a game prefix: that game's groupings only;
    a held-out game: not the deck AUC views it never has).

    Inputs: section (reads `selection`), labels, trained_games,
        scored_held_out_games (the TEST-tier held-out games scored).
    Output: SelectionScalar. Side effects: none.
    Exceptions: ValueError naming the location and listing the valid names.
    """
    text = section.required("selection", str)
    options: dict[str, SelectionScalar] = {}
    trained_groupings = (
        source.grouping for source in labels if source.game in trained_games
    )
    for name in selectable_scalar_names(trained_groupings):
        options[MEAN_PREFIX + name] = SelectionScalar(None, name)
    for game in (*trained_games, *scored_held_out_games):
        groupings = [source.grouping for source in labels if source.game == game]
        names = selectable_scalar_names(groupings)
        if game in scored_held_out_games:
            names -= _EMPTY_HELD_OUT_SCALARS
        for name in names:
            options[f"{game.value}.{name}"] = SelectionScalar(game, name)
    if text not in options:
        raise ValueError(
            f"{section.location_of('selection')} is {text!r}; selectable (higher "
            f"is better): {sorted(options)}"
        )
    return options[text]

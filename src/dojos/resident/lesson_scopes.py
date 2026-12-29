"""Lesson scopes: which lessons a scoped grader compares a lesson with
(plans/archive/step_program.md, component 7: contrastive comparison sets).

A scoped dojo's lessons all carry one scope id; a scoped grader compares
a lesson only with lessons of its id. The setting is per dojo
(`scope:` in a contrastive dojo's config):

- `step` (the default): the whole step, every dojo of the head shape
  whose setting is `step`;
- `game`: the dojos of the same game (a contrastive dojo reads one game);
- `dojo`: its own lessons alone.

A teacher-KL dojo has no setting: its comparison set is forced to the
cards its teacher covers, so every dojo of one teacher and game shares
one scope. ScopeNumbering turns each dojo's ScopeKey into an id, in one
place, at assembly.
"""

from dataclasses import dataclass
from enum import StrEnum

from src.schema.game_id import GameId


class LessonScope(StrEnum):
    """A scoped dojo's configured comparison set (its config's `scope:`)."""

    STEP = "step"
    GAME = "game"
    DOJO = "dojo"


class ScopeKind(StrEnum):
    """What a scope id stands for: a configured scope, or a teacher's
    (teacher-KL, forced)."""

    STEP = "step"
    GAME = "game"
    DOJO = "dojo"
    TEACHER = "teacher"


@dataclass(frozen=True)
class ScopeKey:
    """What one scope id stands for: kind and label (empty for the step;
    the game's value, the dojo's name, or teacher.game). Built through
    of or of_teacher. Two dojos with equal keys share an id.

    Example:
        >>> ScopeKey.of(LessonScope.GAME, dojo="decks.mtg", game=GameId.MTG)
        ScopeKey(kind=<ScopeKind.GAME: 'game'>, label='mtg')
    """

    kind: ScopeKind
    label: str

    @classmethod
    def of(cls, scope: LessonScope, *, dojo: str, game: GameId) -> "ScopeKey":
        """The key of a dojo's configured scope.

        Inputs: scope, dojo (its name), game (its game).
        Output: ScopeKey (STEP: label ""; GAME: the game's value; DOJO:
            the dojo). Side effects: none. Exceptions: none.
        """
        if scope is LessonScope.GAME:
            return cls(ScopeKind.GAME, game.value)
        if scope is LessonScope.DOJO:
            return cls(ScopeKind.DOJO, dojo)
        return STEP_KEY

    @classmethod
    def of_teacher(cls, teacher: str, game: GameId) -> "ScopeKey":
        """A teacher-KL dojo's forced key: its teacher's, on its game.

        Inputs: teacher (the run teacher's name), game. Output: ScopeKey.
        Side effects: none. Exceptions: none.

        Example:
            >>> ScopeKey.of_teacher("ppmi", GameId.MTG).label
            'ppmi.mtg'
        """
        return cls(ScopeKind.TEACHER, f"{teacher}.{game.value}")


STEP_KEY = ScopeKey(ScopeKind.STEP, "")
STEP_SCOPE = 0


class ScopeNumbering:
    """The run's scope ids: STEP_KEY is STEP_SCOPE, every other key the
    next id on first sight (assembly asks in its fixed dojo order, so the
    ids are a pure function of the config).

    Example:
        >>> scopes = ScopeNumbering()
        >>> scopes.id_of(STEP_KEY), scopes.id_of(ScopeKey.of_teacher("t", GameId.MTG))
        (0, 1)
    """

    def __init__(self) -> None:
        """Inputs: none. Output: none. Side effects: none.
        Exceptions: none."""
        self._ids: dict[ScopeKey, int] = {STEP_KEY: STEP_SCOPE}

    def id_of(self, key: ScopeKey) -> int:
        """key's id, numbering it on first sight.

        Inputs: key. Output: int (>= 0). Side effects: numbers a new key.
        Exceptions: none.
        """
        return self._ids.setdefault(key, len(self._ids))

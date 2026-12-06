"""RunTeachers: a resident run's named teachers (the config's teachers:
section), satisfying the dojos' TeacherShelf.

The dojos name a teacher; this composition root opens the deck snapshot
and deck split the teacher counts (through the run's CardShelf, so a
game's decks open once) and loads or builds each view's teacher
(teacher_assembly.teachers_for), once per (name, game) per process.
"""

from types import MappingProxyType
from typing import Mapping

from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.teacher.teacher_cache import Teacher
from src.teacher.teacher_settings import TeacherViews
from src.training.dojo_recipes.card_shelf import CardShelf
from src.training.teacher_assembly import teachers_for


class RunTeachers:
    """Satisfies TeacherShelf (src/dojos/resident/dojo_building.py)."""

    def __init__(
        self,
        shelf: CardShelf,
        holdout: HoldoutSpec,
        views: Mapping[str, TeacherViews],
    ) -> None:
        """Inputs: shelf (the run's), holdout (the run's), views (the
            config's teachers, by name).
        Output: none. Side effects: none (nothing loads until asked).
        Exceptions: none.

        Example:
            >>> RunTeachers(CardShelf(), config.plan.holdout, config.teachers)
        """
        self._shelf = shelf
        self._holdout = holdout
        self._views = dict(views)
        self._loaded: dict[tuple[str, GameId], Mapping[Split, Teacher]] = {}

    def teachers_of(self, name: str, game: GameId) -> Mapping[Split, Teacher]:
        """See TeacherShelf: teachers_for over the game's main deck box,
        cached per (name, game).

        Example:
            >>> RunTeachers(shelf, holdout, views).teachers_of("ppmi", GameId.MTG)[Split.TRAIN]
        """
        # Validate: a configured teacher that builds this game
        views = self._views_of(name, game)

        # Load (or build) once per process
        key = (name, game)
        cached = self._loaded.get(key)
        if cached is None:
            cached = self._loaded_teachers(game, views)
            self._loaded[key] = cached
        return cached

    def _views_of(self, name: str, game: GameId) -> TeacherViews:
        """The named views, refusing an unknown name or a game they lack.

        Private helper - single caller is teachers_of.
        Inputs: name, game. Output: TeacherViews. Side effects: none.
        Exceptions: ValueError naming the teacher (and the known names)
        or the game.
        """
        views = self._views.get(name)
        if views is None:
            raise ValueError(
                f"teacher {name!r} is not in the config's teachers: {sorted(self._views)}"
            )
        if game not in views.games:
            raise ValueError(f"teacher {name!r} builds no {game.value} teacher")
        return views

    def _loaded_teachers(
        self, game: GameId, views: TeacherViews
    ) -> Mapping[Split, Teacher]:
        """teachers_for(game, shelf, holdout, views), read-only.

        Private helper - single caller is teachers_of.
        Inputs: game, views. Output: Split -> Teacher.
        Side effects: as teachers_for (may count decks and write files).
        Exceptions: as teachers_for.
        """
        return MappingProxyType(teachers_for(game, self._shelf, self._holdout, views))

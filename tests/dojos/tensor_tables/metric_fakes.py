"""A small run for tensorizer tests: two_games' card snapshots, the MTG
deck table of deck_table_fakes, and metric parquet files written with
the run's binder versions."""

from pathlib import Path
from uuid import UUID

import pandas as pd
import torch

from src.data_refinement.snapshots.card_snapshot import CardSnapshot
from src.data_refinement.metrics.version_metadata import (
    MetricVersionMetadata,
    MultiGameVersionMetadata,
    write_dataframe_with_multi_game_versions,
    write_dataframe_with_version_metadata,
)
from src.dojos.tensor_tables.card_row_index import CardRowIndex
from src.dojos.tensor_tables.deck_table import DeckTables
from src.dojos.tensor_tables.tensorizer import Tensorizer
from src.schema.game_id import GameId
from tests.dojos.tensor_tables.deck_table_fakes import HOLDOUT, FakeShelf, deck_snapshot
from tests.utils.chunk_inputs.chunk_input_fakes import two_games

CPU = torch.device("cpu")

# MTG rows by tier under HOLDOUT (deck_table_fakes); row 5 is the sentinel
TRAIN_ROWS = [3, 9, 10, 11]
VALIDATION_ROWS = [2, 7, 8, 12]
TEST_ROWS = [0, 1, 4, 6]
SENTINEL_ROW = 5

# A uuid no snapshot holds
STRANGER = "12345678-1234-5678-1234-567812345678"


class MetricRun:
    """The run: card snapshots, deck tables and a tensorizer."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.snapshots: dict[GameId, CardSnapshot] = {
            game: files.card_snapshot for game, files in two_games(root).items()
        }
        self.mtg = self.snapshots[GameId.MTG]
        self.shelf = FakeShelf(deck_snapshot(self.mtg))
        self.deck_tables = DeckTables(self.shelf, self.snapshots, HOLDOUT, CPU)
        self.tensorizer = Tensorizer(
            CardRowIndex.of(self.snapshots), self.snapshots, self.deck_tables, HOLDOUT
        )

    def uuid(self, row: int, game: GameId = GameId.MTG) -> str:
        """The card uuid of game's row, as a string."""
        return str(self.snapshots[game].card_uuids[row])

    def binder_version(self, game: GameId = GameId.MTG) -> str:
        return self.snapshots[game].stamp.card_binder_version

    def metric(
        self, name: str, frame: pd.DataFrame, deck_box: str | None = None
    ) -> Path:
        """frame written as an MTG metric file (naming deck_box, if any)."""
        path = self.root / f"{name}.parquet"
        metadata = MetricVersionMetadata(
            GameId.MTG,
            self.binder_version(),
            requires_deck_box=deck_box is not None,
            deck_box=deck_box,
        )
        write_dataframe_with_version_metadata(frame, path, metadata)
        return path

    def multi_game_metric(self, name: str, frame: pd.DataFrame) -> Path:
        """frame written as an MTG and Gundam metric file."""
        path = self.root / f"{name}.parquet"
        versions = {game: self.binder_version(game) for game in self.snapshots}
        write_dataframe_with_multi_game_versions(
            frame, path, MultiGameVersionMetadata(versions)
        )
        return path


def deck_uuid(deck: int) -> str:
    """deck_table_fakes' deck uuid of deck (its last byte deck + 1)."""
    return str(UUID(bytes=bytes(15) + bytes([deck + 1])))

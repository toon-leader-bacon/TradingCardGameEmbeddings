import math
from datetime import datetime, timezone
from pathlib import Path
from typing import List
from uuid import uuid4

import pandas as pd
import pytest
import torch

from src.data_refinement.card_binder.card_binder import CardBinder
from src.data_refinement.card_binder.card_lookup import CardLookup
from src.dojos.batch import Batch
from src.dojos.dojo import BatchBudget
from src.dojos.generic.dojo_config import DojoConfig
from src.dojos.generic.multi_card_option_selection.dojo import (
    MultiCardOptionSelectionDojo,
)
from src.schema.card import GenericCard, Provenance
from src.schema.data_source import DataSource
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.schema.type_hints import MultiCardInput, TrainingDatum
from tests.dojos.padding import padded

_BUDGET = BatchBudget(max_cost=1000, cost_of=lambda card: 1)


def _card(name: str) -> GenericCard:
    return GenericCard(
        nocab_uuid=uuid4(),
        source_game=GameId.SLAY_THE_SPIRE_2,
        name=name,
        raw_content={},
        provenance=Provenance(
            data_source=DataSource.SPIRE_CODEX,
            source_id=name,
            fetched_at=datetime.now(timezone.utc),
        ),
    )


class _StubDataConstructor:
    """Builds one fixed-value TrainingDatum per row in a chunk, regardless
    of the row's actual content - isolates MultiCardOptionSelectionDojo's
    own wiring (splits/batching/loss) from any particular DataConstructor."""

    def __init__(self, option_cards: MultiCardInput, pick_index: int) -> None:
        self._option_cards = option_cards
        self._pick_index = pick_index

    def build(
        self, chunk: pd.DataFrame, lookup: CardLookup
    ) -> List[TrainingDatum[int]]:
        return [(self._option_cards, self._pick_index) for _ in range(len(chunk))]


class _StubScoringHead:
    def score(self, option_embeddings, context):
        return torch.zeros(len(option_embeddings))


def _write_source(path: Path, num_rows: int) -> None:
    df = pd.DataFrame({"draft_id": [str(uuid4()) for _ in range(num_rows)]})
    df.to_parquet(path, index=False)


class TestMultiCardOptionSelectionDojoSplits:
    def test_training_data_yields_batches_covering_all_rows(
        self, tmp_path: Path
    ) -> None:
        source = tmp_path / "source.parquet"
        _write_source(source, num_rows=100)
        options = [_card("A"), _card("B"), _card("C")]
        dojo = MultiCardOptionSelectionDojo(
            path_to_training_data=source,
            data_constructor=_StubDataConstructor(options, 1),
            card_lookup=CardBinder(),
            holdout=HoldoutSpec.no_holdout(),
            card_embedding_size=4,
            config=DojoConfig(
                rng_seed=0,
                strict_version_check=False,
                output_directory=tmp_path / "splits",
            ),
        )

        batches = list(dojo.batches(Split.TRAIN, _BUDGET))

        total_rows = sum(len(batch.labels) for batch in batches)
        assert total_rows == 80  # 8/1/1 split of 100 rows
        assert all(isinstance(batch, Batch) for batch in batches)

    def test_validation_and_test_data_are_disjoint_from_training(
        self, tmp_path: Path
    ) -> None:
        source = tmp_path / "source.parquet"
        _write_source(source, num_rows=100)
        options = [_card("A"), _card("B")]
        dojo = MultiCardOptionSelectionDojo(
            path_to_training_data=source,
            data_constructor=_StubDataConstructor(options, 0),
            card_lookup=CardBinder(),
            holdout=HoldoutSpec.no_holdout(),
            card_embedding_size=4,
            config=DojoConfig(
                rng_seed=0,
                strict_version_check=False,
                output_directory=tmp_path / "splits",
            ),
        )

        train_rows = sum(
            len(batch.labels) for batch in dojo.batches(Split.TRAIN, _BUDGET)
        )
        validation_rows = sum(
            len(batch.labels) for batch in dojo.batches(Split.VALIDATION, _BUDGET)
        )
        test_rows = sum(
            len(batch.labels) for batch in dojo.batches(Split.TEST, _BUDGET)
        )

        assert (train_rows, validation_rows, test_rows) == (80, 10, 10)


class TestMultiCardOptionSelectionDojoScoringHead:
    def test_scoring_head_is_forwarded_to_decoder_head(self, tmp_path: Path) -> None:
        source = tmp_path / "source.parquet"
        _write_source(source, num_rows=10)
        options = [_card("A"), _card("B")]
        stub_scoring_head = _StubScoringHead()

        dojo = MultiCardOptionSelectionDojo(
            path_to_training_data=source,
            data_constructor=_StubDataConstructor(options, 0),
            card_lookup=CardBinder(),
            holdout=HoldoutSpec.no_holdout(),
            card_embedding_size=4,
            scoring_head=stub_scoring_head,
            config=DojoConfig(
                rng_seed=0,
                strict_version_check=False,
                output_directory=tmp_path / "splits",
            ),
        )

        assert dojo.decoder_head.scoring_head is stub_scoring_head


class TestMultiCardOptionSelectionDojoComputeLoss:
    def test_returns_scalar_loss(self, tmp_path: Path) -> None:
        source = tmp_path / "source.parquet"
        _write_source(source, num_rows=10)
        options = [_card("A"), _card("B")]
        dojo = MultiCardOptionSelectionDojo(
            path_to_training_data=source,
            data_constructor=_StubDataConstructor(options, 0),
            card_lookup=CardBinder(),
            holdout=HoldoutSpec.no_holdout(),
            card_embedding_size=4,
            config=DojoConfig(
                rng_seed=0,
                strict_version_check=False,
                output_directory=tmp_path / "splits",
            ),
        )
        # Two examples with different pack sizes - compute_loss must
        # handle the ragged BatchedMultiCardEmbedding shape correctly.
        embeddings = padded([[torch.randn(4), torch.randn(4)], [torch.randn(4)]])
        labels = [1, 0]

        loss = dojo.compute_loss(embeddings, Batch([options] * len(labels), labels))

        assert loss.shape == ()

    def test_raises_on_mismatched_lengths(self, tmp_path: Path) -> None:
        source = tmp_path / "source.parquet"
        _write_source(source, num_rows=10)
        options = [_card("A"), _card("B")]
        dojo = MultiCardOptionSelectionDojo(
            path_to_training_data=source,
            data_constructor=_StubDataConstructor(options, 0),
            card_lookup=CardBinder(),
            holdout=HoldoutSpec.no_holdout(),
            card_embedding_size=4,
            config=DojoConfig(
                rng_seed=0,
                strict_version_check=False,
                output_directory=tmp_path / "splits",
            ),
        )

        with pytest.raises(ValueError):
            dojo.compute_loss(
                padded([[torch.randn(4)]]), Batch([options] * len([0, 1]), [0, 1])
            )


class TestMultiCardOptionSelectionDojoBaseline:
    def test_baseline_is_ln_of_the_pack_size(self, tmp_path: Path) -> None:
        source = tmp_path / "source.parquet"
        _write_source(source, num_rows=20)
        options = [_card("A"), _card("B"), _card("C"), _card("D")]
        dojo = MultiCardOptionSelectionDojo(
            path_to_training_data=source,
            data_constructor=_StubDataConstructor(options, 0),
            card_lookup=CardBinder(),
            holdout=HoldoutSpec.no_holdout(),
            card_embedding_size=4,
            config=DojoConfig(
                rng_seed=0,
                strict_version_check=False,
                output_directory=tmp_path / "splits",
            ),
        )

        batch = next(dojo.batches(Split.VALIDATION, _BUDGET))
        assert math.isclose(dojo.baseline_loss(batch), math.log(4))

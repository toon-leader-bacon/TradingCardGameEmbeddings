import importlib.util
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
import yaml

from src.schema.game_id import GameId
from src.training.object_training.diet.prefetching_batch_streams import (
    NO_BATCH_WARMING,
)
from src.training.object_training.plan import HardwareLimits

_SCRIPT = Path("scripts/run_training.py")


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_training_script", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_trainable_parameter_count_skips_frozen_parameters() -> None:
    script = _load_script()
    model = torch.nn.Sequential(torch.nn.Linear(2, 3), torch.nn.Linear(3, 1))
    model[0].requires_grad_(False)
    assert script.trainable_parameter_count(model) == 4


def test_the_run_directory_records_the_config(tmp_path: Path) -> None:
    script = _load_script()
    run_directory = tmp_path / "runs" / "a"
    document = {"seed": 1, "phases": [{"name": "frozen"}]}

    script._create_run_directory(run_directory, document)

    written = (run_directory / "run_config.yaml").read_text(encoding="utf-8")
    assert yaml.safe_load(written) == document


def test_every_card_costs_one() -> None:
    assert _load_script().card_cost(object()) == 1


class _WarmRecorder:
    """Fake model: records warm() calls and reports no cache stats."""

    def __init__(self) -> None:
        self.warmed: list[tuple[int, str]] = []

    def warm(self, cards: list[Any], precision: str) -> None:
        self.warmed.append((len(cards), precision))

    def feature_cache_stats(self) -> None:
        return None


class _FakeShelf:
    """Fake CardShelf: every game's binder holds `count` placeholder cards."""

    def __init__(self, count_by_game: dict[GameId, int]) -> None:
        self._count_by_game = count_by_game

    def card_binder(self, game: GameId) -> Any:
        count = self._count_by_game[game]
        return SimpleNamespace(all_cards=lambda source_game: [object()] * count)


def test_warm_feature_cache_warms_every_listed_game_at_the_run_precision() -> None:
    script = _load_script()
    model = _WarmRecorder()
    config = SimpleNamespace(
        warm_feature_cache=(GameId.GWENT, GameId.MTG),
        limits=SimpleNamespace(precision="fp16"),
    )
    shelf = _FakeShelf({GameId.GWENT: 3, GameId.MTG: 5})
    script.warm_feature_cache(model, config, shelf)
    assert model.warmed == [(3, "fp16"), (5, "fp16")]


def test_warm_feature_cache_without_games_does_nothing() -> None:
    script = _load_script()
    model = _WarmRecorder()
    config = SimpleNamespace(
        warm_feature_cache=(), limits=SimpleNamespace(precision="fp16")
    )
    script.warm_feature_cache(model, config, _FakeShelf({}))
    assert model.warmed == []


def test_closing_feature_cache_closes_even_when_the_body_raises() -> None:
    script = _load_script()
    closed: list[bool] = []
    model = SimpleNamespace(close_feature_cache=lambda: closed.append(True))
    with pytest.raises(RuntimeError):
        with script.closing_feature_cache(model):
            raise RuntimeError("boom")
    assert closed == [True]


def _model_with(cache: object) -> Any:
    return SimpleNamespace(card_pipeline=SimpleNamespace(feature_cache=cache))


def test_batch_warmer_for_warms_nothing_without_prefetch_or_without_a_cache() -> None:
    script = _load_script()
    cached = _model_with(SimpleNamespace())
    off = HardwareLimits(max_batch_cost=8, precision="fp16")
    on = HardwareLimits(max_batch_cost=8, precision="fp16", prefetch_depth=4)
    assert script.batch_warmer_for(cached, off) is NO_BATCH_WARMING
    assert script.batch_warmer_for(_model_with(None), on) is NO_BATCH_WARMING


def test_batch_warmer_for_warms_a_cached_model_and_checks_its_precision() -> None:
    script = _load_script()
    fingerprint = SimpleNamespace(compute_precision="fp16")
    model = _model_with(SimpleNamespace(fingerprint=fingerprint))
    warmer = script.batch_warmer_for(
        model, HardwareLimits(max_batch_cost=8, precision="fp16", prefetch_depth=4)
    )
    assert warmer is not NO_BATCH_WARMING
    with pytest.raises(ValueError, match="built for fp16"):
        script.batch_warmer_for(
            model, HardwareLimits(max_batch_cost=8, precision="fp32", prefetch_depth=4)
        )

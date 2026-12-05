"""Fixtures for the resident model's tests."""

import pytest

from src.encoder_model.text_encoder import TextEncoder
from src.training.resident import chunked_model_spec
from tests.encoder_model.fakes import FakeTextEncoder


@pytest.fixture
def fake_text_encoders(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Load FakeTextEncoder for any checkpoint; returns the checkpoints
    asked for, in order."""
    asked: list[str] = []

    def load(checkpoint: str) -> TextEncoder:
        asked.append(checkpoint)
        return FakeTextEncoder()

    monkeypatch.setattr(chunked_model_spec, "load_text_encoder", load)
    return asked

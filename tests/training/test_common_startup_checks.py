from pathlib import Path

import pytest
import torch

from src.training.common.config_parsing.config_section import ConfigSection
from src.training.common.config_parsing.device_parsing import (
    parse_device,
    require_device,
)
from src.training.common.run_directory import require_new_run_directory


def test_the_device_key_parses_to_a_torch_device() -> None:
    section = ConfigSection({"device": "cuda:1"}, "config")
    assert parse_device(section) == torch.device("cuda", 1)


def test_a_malformed_device_names_its_location() -> None:
    section = ConfigSection({"device": "gpu please"}, "config")
    with pytest.raises(ValueError, match="config.device 'gpu please'"):
        parse_device(section)


def test_a_missing_device_is_refused() -> None:
    with pytest.raises(ValueError, match="device"):
        parse_device(ConfigSection({}, "config"))


def test_cpu_is_always_an_available_device() -> None:
    require_device(torch.device("cpu"))


@pytest.mark.skipif(torch.cuda.is_available(), reason="needs a machine without a GPU")
def test_cuda_without_a_gpu_is_refused() -> None:
    with pytest.raises(RuntimeError, match="no GPU"):
        require_device(torch.device("cuda"))


def test_an_existing_run_directory_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="already exists"):
        require_new_run_directory(tmp_path)
    require_new_run_directory(tmp_path / "new")

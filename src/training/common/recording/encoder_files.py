"""The encoder-only files of a checkpoint, written by both trainers and
read by evaluation (the module that writes these files also reads them).

A checkpoint directory holds `encoder.pt` (the encoder's weights: the
published artifact), `model_spec.yaml` (the architecture, as a `model:`
block) and `holdout.json` (the HoldoutSpec the run trained with). Each
trainer adds its own `manifest.json` (and the object trainer its
`state.pt`) beside them, inside a `staged_directory`.
"""

import dataclasses
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Mapping

import torch
import yaml
from torch import nn

from src.encoder_model.card_encoder_model import CardEncoderModel
from src.encoder_model.precision import Precision
from src.schema.holdout import HoldoutSpec
from src.training.common.config_parsing.config_document import read_config_document
from src.training.common.config_parsing.config_section import ConfigSection
from src.training.common.config_parsing.model_parsing import model_block, parse_model
from src.training.common.model_building import build_model
from src.training.common.model_spec import ModelSpec, TokenWhiteningSpec

ENCODER_FILE = "encoder.pt"
MODEL_SPEC_FILE = "model_spec.yaml"
HOLDOUT_FILE = "holdout.json"
# Written by each trainer itself, beside the encoder files
MANIFEST_FILE = "manifest.json"
# A run's config copy; only older checkpoints' architecture comes from it
RUN_CONFIG_FILE = "run_config.yaml"

_MODEL_KEY = "model"
_STAGING_SUFFIX = ".tmp"

# A recorded path -> the path to load it from
_PathMap = Callable[[Path], Path]


@dataclass(frozen=True, eq=False)
class EncoderFiles:
    """What write_encoder_files writes.

    weights: the encoder's state dict (the object trainer passes
        encoder_only_state_dict(), the resident trainer its model's
        state_dict()); tensors are saved as they are.
    spec: the run's ModelSpec, its enrichment.stats_path already the run
        directory's copy (with_run_whitening_stats).
    holdout: the run's HoldoutSpec.
    run_directory: the run's directory; model_spec.yaml records stats_path
        relative to it.
    """

    weights: Mapping[str, torch.Tensor]
    spec: ModelSpec
    holdout: HoldoutSpec
    run_directory: Path


def write_encoder_files(directory: Path, files: EncoderFiles) -> None:
    """Write encoder.pt, model_spec.yaml and holdout.json into directory.
    No staging and no manifest: callers write inside a staged_directory.

    Inputs: directory (must exist; usually a staging directory), files.
    Output: none.
    Side effects: writes three files.
    Exceptions: ValueError if files.spec.enrichment.stats_path is not
        inside files.run_directory (nothing is written); OSError.

    Example:
        >>> with staged_directory(run_directory / "latest") as staging:
        ...     write_encoder_files(staging, EncoderFiles(weights, spec, holdout, run_directory))
    """
    # Checked first, so a bad spec leaves directory empty
    block = model_block(files.spec, relative_to=files.run_directory)
    torch.save(dict(files.weights), directory / ENCODER_FILE)
    with (directory / MODEL_SPEC_FILE).open("w", encoding="utf-8") as spec_file:
        yaml.safe_dump({_MODEL_KEY: block}, spec_file, sort_keys=False)
    (directory / HOLDOUT_FILE).write_text(files.holdout.to_json())


@contextmanager
def staged_directory(final: Path) -> Iterator[Path]:
    """A staging directory beside final that replaces final when the body
    ends cleanly, so a crash mid-write never leaves a half-written
    directory under the final name.

    Inputs: final (its parent is created if needed).
    Output: a context manager yielding the (new, empty) staging directory.
    Side effects: creates the staging directory; on a clean exit deletes
        final and renames the staging directory to it; on an exception
        deletes the staging directory and leaves final as it was.
    Exceptions: whatever the body raises; OSError. A failure in the final
        swap (final deleted, rename fails) loses final.

    Example:
        >>> with staged_directory(run_directory / "latest") as staging:
        ...     (staging / "manifest.json").write_text("{}")
    """
    staging = final.with_name(final.name + _STAGING_SUFFIX)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        yield staging
        shutil.rmtree(final, ignore_errors=True)
        staging.rename(final)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def load_checkpoint_holdout(checkpoint_dir: Path) -> HoldoutSpec:
    """The HoldoutSpec the checkpoint's run trained with.

    Inputs: checkpoint_dir (Path), one directory a trainer wrote.
    Output: HoldoutSpec parsed from checkpoint_dir/holdout.json.
    Side effects: reads the file.
    Exceptions: FileNotFoundError if holdout.json is absent (checkpoints
        written before it existed); ValueError if it does not parse.

    Example:
        >>> load_checkpoint_holdout(Path("runs/a/pretrain_round0007"))
        HoldoutSpec(seed=0, tier_ratios=(8.0, 1.0, 1.0), held_out_games=HeldOutGames())
    """
    return HoldoutSpec.from_json((checkpoint_dir / HOLDOUT_FILE).read_text())


def load_encoder_weights(checkpoint_dir: Path, model: nn.Module) -> None:
    """Load the checkpoint's encoder.pt into a caller-constructed model.

    The caller builds the same architecture the run trained; the weights
    are loaded onto the CPU, then copied onto whatever device model is on.

    Inputs: checkpoint_dir (Path), model (nn.Module).
    Output: None.
    Side effects: overwrites model's weights in place.
    Exceptions: FileNotFoundError if encoder.pt is absent; RuntimeError if
        its keys or shapes do not match model (strict load).

    Example:
        >>> model = SingleCardModel(card_pipeline)
        >>> load_encoder_weights(Path("runs/a/pretrain_round0007"), model)
    """
    # Read on the CPU with weights_only (no pickled code), then strict-load
    weights = torch.load(
        checkpoint_dir / ENCODER_FILE, map_location="cpu", weights_only=True
    )
    model.load_state_dict(weights, strict=True)


def load_checkpoint_model(
    directory: Path,
    device: torch.device,
    compute_precision: Precision,
    keep_feature_cache: bool = False,
) -> CardEncoderModel:
    """Rebuild a checkpoint's model from its recorded architecture and load
    its weights.

    The architecture is model_spec.yaml's; its relative stats_path is read
    against the run directory (directory's parent). A checkpoint written
    before model_spec.yaml existed falls back to the run directory's
    run_config.yaml `model:` block, whose working-directory stats_path is
    replaced by the copy of that file name in the run directory.

    Inputs: directory (one checkpoint directory), device, compute_precision
        (the autocast the model will run under), keep_feature_cache (False:
        the spec's feature cache is dropped, so loading never opens the
        SQLite tier or reserves VRAM).
    Output: CardEncoderModel on device, in training mode (as built).
    Side effects: reads the checkpoint and the stats file; may download
        the pretrained text encoder.
    Exceptions: FileNotFoundError if neither model_spec.yaml nor the run's
        run_config.yaml exists, or encoder.pt is absent; ValueError for a
        malformed `model:` block; RuntimeError if the weights do not fit.

    Example:
        >>> model = load_checkpoint_model(Path("runs/a/latest"), torch.device("cuda"), "fp16")
    """
    spec = _checkpoint_spec(directory)
    if not keep_feature_cache:
        spec = dataclasses.replace(spec, feature_cache=None)
    model = build_model(spec, compute_precision=compute_precision)
    load_encoder_weights(directory, model)
    return model.to(device)


def _checkpoint_spec(directory: Path) -> ModelSpec:
    """Private helper - single caller is load_checkpoint_model.

    Inputs: directory (a checkpoint directory).
    Output: the ModelSpec it was trained with, stats_path pointing at the
        run directory's copy.
    Side effects: reads model_spec.yaml or the run's run_config.yaml.
    Exceptions: as load_checkpoint_model.
    """
    run_directory = directory.parent
    spec_path = directory / MODEL_SPEC_FILE
    if spec_path.exists():
        document = read_config_document(spec_path)
        spec = parse_model(ConfigSection(document[_MODEL_KEY], _MODEL_KEY))
        # Recorded relative to the run directory (an absolute path stays)
        return _with_stats_path(spec, lambda path: run_directory / path)
    # Older runs: the config copy recorded a working-directory path to the
    # copy; look the copy up by its file name in the run directory instead
    document = read_config_document(run_directory / RUN_CONFIG_FILE)
    spec = parse_model(ConfigSection(document[_MODEL_KEY], _MODEL_KEY))
    return _with_stats_path(spec, lambda path: run_directory / path.name)


def _with_stats_path(spec: ModelSpec, relocate: _PathMap) -> ModelSpec:
    """Private helper - consumers are _checkpoint_spec's two branches.

    Inputs: spec, relocate (recorded stats_path -> the path to load).
    Output: spec with enrichment.stats_path relocated; spec itself without
        token whitening. Side effects: none. Exceptions: none.
    """
    if spec.enrichment is None:
        return spec
    relocated = TokenWhiteningSpec(relocate(spec.enrichment.stats_path))
    return dataclasses.replace(spec, enrichment=relocated)

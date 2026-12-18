"""A chunked model's checkpoint directory: what rebuilds the model from
the directory alone.

    encoder.pt           the model's state_dict (key normalization
                         buffers, reader, embedding head, context stage)
    model_spec.yaml      the ChunkedModelSpec (model_config_of), its file
                         paths pointing at the copies below (bare names)
    frozen_stages.json   the frozen encoder's fingerprint at save time
                         (text encoder revision included)
    key_registry.json    the KeyRegistry's names, in id order
    holdout.json         the run's HoldoutSpec
    trained_games.json   the games the diets trained so far (sorted
                         values): what the final check may score as trained
    whitening_stats.pt   a copy of the run's whitening stats (if any)
    key_statistics.pt    a copy of the run's key statistics (if any)

The trainer's checkpointer (naming, retention, latest/'s optimizer and
head state) writes these through save_chunked_model, staging the
directory and renaming it so a crash never leaves a half-written
checkpoint; evaluation reads them through load_chunked_checkpoint.
"""

import dataclasses
import json
import shutil
from pathlib import Path
from typing import Callable

import torch
import yaml

from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.encoder_model.chunked.key_registry import (
    KeyRegistry,
    key_name_pairs,
    key_names_of,
)
from src.encoder_model.chunked.key_statistics import KeyStatistics
from src.encoder_model.feature_cache.frozen_stage_fingerprint import (
    FrozenStageFingerprint,
)
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.training.config_parsing.chunked_model_parsing import (
    model_config_of,
    parse_chunked_model,
)
from src.training.config_parsing.config_section import ConfigSection
from src.training.model_spec import FeatureCacheSpec
from src.training.resident.chunked_model_spec import (
    ChunkedModelSpec,
    build_chunked_model,
    build_frozen_chunk_encoder,
)

# The directory's file names. HOLDOUT_FILE matches the object path's
# checkpoints (src/training/recording/checkpointer.py), so
# load_checkpoint_holdout reads either kind
ENCODER_FILE = "encoder.pt"
MODEL_SPEC_FILE = "model_spec.yaml"
FROZEN_STAGES_FILE = "frozen_stages.json"
KEY_REGISTRY_FILE = "key_registry.json"
HOLDOUT_FILE = "holdout.json"
TRAINED_GAMES_FILE = "trained_games.json"
WHITENING_STATS_FILE = "whitening_stats.pt"
KEY_STATISTICS_FILE = "key_statistics.pt"

# The prefix of the normalization's buffers in the model's state_dict
_NORMALIZATION_PREFIX = "normalization."


def save_chunked_model(
    directory: Path,
    model: ChunkedCardModel,
    spec: ChunkedModelSpec,
    holdout: HoldoutSpec,
    trained_games: frozenset[GameId],
) -> None:
    """Write model's checkpoint files into directory (created if needed;
    existing files of the same names are replaced). The caller stages
    and renames the directory for atomicity.

    Inputs: directory, model (built from spec), spec (its stats paths
        readable now: they are copied), holdout (the run's),
        trained_games (the games its diets trained up to this round).
    Output: none.
    Side effects: creates directory; writes the files listed in the
        module docstring; copies the stats files spec names.
    Exceptions: FileNotFoundError for a missing stats file; OSError on a
        write failure.

    Example:
        >>> save_chunked_model(run_dir / "latest", model, config.model, plan.holdout, games)
    """
    directory.mkdir(parents=True, exist_ok=True)

    # The stats files travel with the checkpoint; the spec names the copies
    recorded = _with_stats_paths(
        spec, lambda path, name: _copied_into(directory, path, name)
    )

    # The model's state and everything that rebuilds it
    torch.save(model.state_dict(), directory / ENCODER_FILE)
    _write_text(directory / MODEL_SPEC_FILE, yaml.safe_dump(model_config_of(recorded)))
    _write_text(directory / FROZEN_STAGES_FILE, model.encoder.fingerprint.to_json())
    _write_text(
        directory / KEY_REGISTRY_FILE,
        json.dumps(key_name_pairs(model.registry.names())),
    )
    _write_text(directory / HOLDOUT_FILE, holdout.to_json())
    _write_text(
        directory / TRAINED_GAMES_FILE,
        json.dumps(sorted(game.value for game in trained_games)),
    )


def load_trained_games(directory: Path) -> frozenset[GameId]:
    """The games a checkpoint's diets trained (trained_games.json).

    Inputs: directory (save_chunked_model's). Output: frozenset.
    Side effects: reads the file.
    Exceptions: FileNotFoundError; ValueError for a malformed file or an
        unknown game.

    Example:
        >>> load_trained_games(Path("runs/x/phase1_round0004"))
        frozenset({<GameId.MTG: 'mtg'>})
    """
    path = directory / TRAINED_GAMES_FILE
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not all(isinstance(v, str) for v in values):
        raise ValueError(f"{path}: need a list of game names")
    try:
        return frozenset(GameId(value) for value in values)
    except ValueError as error:
        raise ValueError(f"{path}: {error}") from error


def load_chunked_checkpoint(
    directory: Path,
    device: torch.device,
    feature_cache: FeatureCacheSpec | None = None,
) -> ChunkedCardModel:
    """Rebuild the model a checkpoint directory holds, from its files
    alone, its state on device.

    The rebuilt frozen encoder must have exactly the recorded fingerprint
    (a text encoder that now loads another revision is refused). The key
    statistics copy is authoritative: the normalization is rebuilt from
    it, and encoder.pt's normalization buffers must equal it. A
    checkpoint chunked by another chunker version than the code's is
    refused (build_chunked_model).

    Inputs: directory (written by save_chunked_model), device,
        feature_cache (a cache for the frozen stages, or None).
    Output: ChunkedCardModel in eval mode, on device.
    Side effects: reads the directory; loads the text encoder (may
        download it); with feature_cache, assembles that cache (its disk
        tier keyed by the rebuilt stages) before the stages are checked.
    Exceptions: FileNotFoundError for a missing file; ValueError for a
        malformed file, other frozen stages, another chunker version,
        statistics that do not fit, or normalization buffers that differ
        from the statistics'; RuntimeError from load_state_dict for
        missing or unexpected state keys.

    Example:
        >>> model = load_chunked_checkpoint(Path("runs/x/phase1_round0004"), device)
    """
    result = _fresh_model(directory, device, feature_cache)

    # The trained state over the fresh one, its normalization unchanged
    state = torch.load(directory / ENCODER_FILE, map_location=device, weights_only=True)
    _require_same_normalization(result, state)
    result.load_state_dict(state)
    result.eval()
    return result


def load_untrained_chunked_model(
    directory: Path,
    device: torch.device,
    feature_cache: FeatureCacheSpec | None,
    seed: int,
) -> ChunkedCardModel:
    """The model a checkpoint directory describes, untrained: its frozen
    stages, key registry and key normalization (statistics of the data,
    not training) as load_chunked_checkpoint rebuilds them, every
    trainable weight freshly initialised under seed; encoder.pt is never
    read. The final check's untrained control.

    Inputs: directory (save_chunked_model's), device, feature_cache (or
        None), seed (seeds the initialisation in a forked RNG; the same
        seed gives the same weights on the same device kind).
    Output: ChunkedCardModel in eval mode, on device.
    Side effects: as load_chunked_checkpoint, without reading encoder.pt;
        the global RNG state is restored after.
    Exceptions: as load_chunked_checkpoint, but for encoder.pt's.

    Example:
        >>> control = load_untrained_chunked_model(Path("runs/x/best"), device, None, 0)
    """
    devices = [device] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        result = _fresh_model(directory, device, feature_cache)
    result.eval()
    return result


def _fresh_model(
    directory: Path, device: torch.device, feature_cache: FeatureCacheSpec | None
) -> ChunkedCardModel:
    """The model directory's files describe, freshly initialised: the
    spec (its stats paths under directory), the run-local key ids, the
    key statistics, and the frozen stages rebuilt exactly as recorded.

    Private helper - consumers are load_chunked_checkpoint and
        load_untrained_chunked_model.
    Inputs: directory, device, feature_cache. Output: ChunkedCardModel
        (training mode, fresh weights).
    Side effects: as load_chunked_checkpoint, but for encoder.pt.
    Exceptions: as load_chunked_checkpoint, but for encoder.pt's.
    """
    spec = _with_stats_paths(
        _spec_of(directory / MODEL_SPEC_FILE), lambda path, _: directory / path
    )
    registry = _registry_of(directory / KEY_REGISTRY_FILE)
    statistics = None
    if spec.key_normalization is not None:
        statistics = KeyStatistics.load(spec.key_normalization.statistics)
    encoder = build_frozen_chunk_encoder(spec.frozen, device, feature_cache)
    _require_recorded_stages(directory / FROZEN_STAGES_FILE, encoder.fingerprint)
    return build_chunked_model(spec, encoder, registry, statistics, device)


def _with_stats_paths(
    spec: ChunkedModelSpec, relocate: Callable[[Path, str], Path]
) -> ChunkedModelSpec:
    """spec with each stats file path it names replaced by
    relocate(path, its checkpoint file name). The one list of which spec
    fields are files and what a checkpoint calls their copies.

    Private helper - consumers are save_chunked_model (copy in, name the
    copy) and _fresh_model (take the names under the directory).
    Inputs: spec, relocate. Output: ChunkedModelSpec.
    Side effects: whatever relocate does. Exceptions: whatever relocate
        raises.
    """
    result = spec
    whitening = spec.frozen.whitening_stats
    if whitening is not None:
        frozen = dataclasses.replace(
            spec.frozen, whitening_stats=relocate(whitening, WHITENING_STATS_FILE)
        )
        result = dataclasses.replace(result, frozen=frozen)
    normalization = spec.key_normalization
    if normalization is not None:
        moved = dataclasses.replace(
            normalization,
            statistics=relocate(normalization.statistics, KEY_STATISTICS_FILE),
        )
        result = dataclasses.replace(result, key_normalization=moved)
    return result


def _copied_into(directory: Path, path: Path, name: str) -> Path:
    """Copy path into directory as name; the copy's bare name, as a
    checkpoint's spec records it.

    Private helper - single consumer is save_chunked_model (through
    _with_stats_paths).
    Inputs: directory, path, name. Output: Path(name).
    Side effects: copies the file. Exceptions: FileNotFoundError, OSError.
    """
    shutil.copyfile(path, directory / name)
    return Path(name)


def _write_text(path: Path, text: str) -> None:
    """Write text to path as UTF-8.

    Private helper - consumers are save_chunked_model's writes.
    Inputs: path, text. Output: none. Side effects: writes path.
    Exceptions: OSError.
    """
    path.write_text(text, encoding="utf-8")


def _spec_of(path: Path) -> ChunkedModelSpec:
    """A model_spec.yaml file -> ChunkedModelSpec (parse_chunked_model,
    strict).

    Private helper - single caller is _fresh_model.
    Inputs: path. Output: ChunkedModelSpec. Side effects: reads path.
    Exceptions: FileNotFoundError; ValueError for malformed contents.
    """
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} is not a model spec mapping")
    return parse_chunked_model(ConfigSection(raw, str(path)))


def _registry_of(path: Path) -> KeyRegistry:
    """A key_registry.json file -> KeyRegistry.

    Private helper - single caller is _fresh_model.
    Inputs: path. Output: KeyRegistry. Side effects: reads path.
    Exceptions: FileNotFoundError; ValueError for malformed contents, an
        unknown game or a repeated name.
    """
    pairs = json.loads(path.read_text(encoding="utf-8"))
    return KeyRegistry(key_names_of(pairs, str(path)))


def _require_recorded_stages(path: Path, built: FrozenStageFingerprint) -> None:
    """Raise unless the fingerprint recorded at path equals built's.

    Private helper - single caller is _fresh_model.
    Inputs: path (frozen_stages.json), built (the rebuilt encoder's).
    Output: none. Side effects: reads path.
    Exceptions: FileNotFoundError; ValueError naming both stages.
    """
    recorded = FrozenStageFingerprint.from_json(path.read_text(encoding="utf-8"))
    if recorded != built:
        raise ValueError(
            f"the checkpoint was trained on frozen stages {recorded.describe()}; "
            f"they now build as {built.describe()}"
        )


def _require_same_normalization(
    model: ChunkedCardModel, state: dict[str, torch.Tensor]
) -> None:
    """Raise unless state's normalization buffers are exactly model's
    (rebuilt from the statistics file): the same names, and equal
    tensors.

    Private helper - single caller is load_chunked_checkpoint.
    Inputs: model, state (encoder.pt's state_dict). Output: none.
    Side effects: compares tensors on their device.
    Exceptions: ValueError naming the first differing buffer.
    """
    rebuilt = {
        name: tensor
        for name, tensor in model.state_dict().items()
        if name.startswith(_NORMALIZATION_PREFIX)
    }
    saved = {
        name: tensor
        for name, tensor in state.items()
        if name.startswith(_NORMALIZATION_PREFIX)
    }
    if set(rebuilt) != set(saved):
        raise ValueError(
            "the checkpoint's key normalization does not match its model spec: "
            f"buffers {sorted(saved)} saved, {sorted(rebuilt)} rebuilt"
        )
    for name, tensor in rebuilt.items():
        if not torch.equal(tensor, saved[name].to(tensor.device)):
            raise ValueError(
                f"the checkpoint's {name} differs from its key statistics file"
            )

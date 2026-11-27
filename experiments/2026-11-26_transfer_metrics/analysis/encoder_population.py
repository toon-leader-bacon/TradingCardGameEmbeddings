"""The encoders this experiment scores (NOTEBOOK.md, "Population"): every
knob-sweeps checkpoint, the frozen mean, untrained heads, E1 layer taps
and E4 concatenations, each as a function from canonical X to embeddings.

Checkpoint heads are rebuilt from model_spec.yaml and the head's slice of
encoder.pt (the frozen ModernBERT weights in the file are not kept), so
memory does not grow with the number of encoders. Every checkpoint's
enrichment (whitening) tensors are checked against the reference's: one
canonical X must stand for all of them.

    from encoder_population import population, embed
    for encoder in population(reference_enrichment):
        embeddings = embed(encoder, x)
"""

import hashlib
import re
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Iterator

import torch
import yaml

from src.encoder_model.embedding_head import ResidualMlpEmbeddingHead
from src.training.common.config_parsing.config_document import read_config_document
from src.training.common.model_building import build_model
from src.training.resident_training.resident_config import parse_resident_config

SWEEPS = Path("data/runs/2026-11-22_resident_knob_sweeps")
SWEEP_CONFIGS = Path("experiments/2026-11-22_resident_knob_sweeps/configs")
BATCHES = ("batch0", "batch1", "batch2", "batch3", "batch4", "recentre")
_HEAD_PREFIX = "card_pipeline.embedding_head."
_ENRICHMENT_PREFIX = "card_pipeline.enrichment."
_SEED_SUFFIX = re.compile(r"_s\d+$")
POOLED_WIDTH = 768

UNTRAINED_CONFIGS = {
    "untrained_base": SWEEP_CONFIGS / "base.yaml",
    "untrained_depth12": SWEEP_CONFIGS / "batch2" / "depth12.yaml",
    "untrained_width1024_depth12": SWEEP_CONFIGS / "batch4" / "width1024_depth12.yaml",
}
E4_RUNS = (
    "batch0/base_s0",
    "batch2/depth12",
    "batch3/depth12_s1",
    "batch3/decks_only_depth12",
    "batch4/self_2to1_depth12",
    "batch4/width1024_depth12",
    "batch4/width2048_depth6",
    "batch2/width4096",
)
E1_RUNS = (
    "batch2/depth6",
    "batch2/depth12",
    "batch3/depth24",
    "batch4/width1024_depth12",
)
E1_EVERY = 3


class EncoderKind(StrEnum):
    """What a row of the population is."""

    CHECKPOINT = "checkpoint"
    FROZEN = "frozen"
    UNTRAINED = "untrained"
    TAP = "e1_tap"
    CONCAT = "e4_concat"


@dataclass(frozen=True)
class EncoderSpec:
    """One encoder to score, before loading.

    label: unique (scores CSV key). config: the seed-free recipe the
        bootstrap resamples. run: "batch/probe" for checkpoint-backed rows.
    tap_blocks: TAP only, the residual blocks applied (0 = after the input
        projection). config_path: UNTRAINED only.
    """

    label: str
    config: str
    kind: EncoderKind
    run: str | None = None
    tap_blocks: int | None = None
    config_path: Path | None = None


@dataclass(frozen=True, eq=False)
class LoadedEncoder:
    """An encoder ready to embed: its spec and its head (None: frozen)."""

    spec: EncoderSpec
    head: ResidualMlpEmbeddingHead | None


def population_specs() -> list[EncoderSpec]:
    """Every encoder of the experiment, controls first.

    Inputs: none. Output: list[EncoderSpec].
    Side effects: lists the sweep's run directories.
    Exceptions: none.

    Example:
        >>> population_specs()[0].label
        'frozen_mean'
    """
    specs = [EncoderSpec("frozen_mean", "frozen_mean", EncoderKind.FROZEN)]
    specs += [
        EncoderSpec(label, label, EncoderKind.UNTRAINED, config_path=path)
        for label, path in UNTRAINED_CONFIGS.items()
    ]
    for run in sweep_runs():
        probe = run.split("/")[1]
        specs.append(
            EncoderSpec(run, _SEED_SUFFIX.sub("", probe), EncoderKind.CHECKPOINT, run)
        )
    specs += [
        EncoderSpec(
            f"e4:{run}",
            f"e4:{_SEED_SUFFIX.sub('', run.split('/')[1])}",
            EncoderKind.CONCAT,
            run,
        )
        for run in E4_RUNS
    ]
    for run in E1_RUNS:
        blocks = _block_count(SWEEPS / run / "latest")
        for tap in range(0, blocks, E1_EVERY):
            label = f"e1:{run}@{tap}"
            specs.append(
                EncoderSpec(label, label, EncoderKind.TAP, run, tap_blocks=tap)
            )
    return specs


def sweep_runs() -> list[str]:
    """Every knob-sweeps run with a latest/ checkpoint, as "batch/probe".

    Inputs: none. Output: sorted list. Side effects: lists directories.
    Exceptions: none.

    Example:
        >>> sweep_runs()[0]
        'batch0/base_s0'
    """
    return sorted(
        f"{batch}/{path.name}"
        for batch in BATCHES
        for path in (SWEEPS / batch).iterdir()
        if (path / "latest" / "encoder.pt").exists()
    )


def load_encoder(
    spec: EncoderSpec, reference_enrichment: str, device: torch.device
) -> LoadedEncoder:
    """spec's head on device (eval mode), its enrichment checked.

    Inputs: spec, reference_enrichment (enrichment_digest of the X
        model's checkpoint), device.
    Output: LoadedEncoder.
    Side effects: reads encoder.pt (or builds a model for UNTRAINED).
    Exceptions: ValueError for another enrichment or a non-residual head.

    Example:
        >>> load_encoder(spec, digest, torch.device("cuda")).head.output_dim
        256
    """
    if spec.kind == EncoderKind.FROZEN:
        return LoadedEncoder(spec, None)
    if spec.kind == EncoderKind.UNTRAINED:
        assert spec.config_path is not None
        resident = parse_resident_config(read_config_document(spec.config_path))
        model = build_model(resident.model, seed=resident.seed)
        head = model.card_pipeline.embedding_head
        del model
        return LoadedEncoder(spec, head.to(device).eval())  # type: ignore[arg-type]
    assert spec.run is not None
    return LoadedEncoder(
        spec,
        _checkpoint_head(SWEEPS / spec.run / "latest", reference_enrichment, device),
    )


def enrichment_digest(checkpoint: Path) -> str:
    """sha256 over the checkpoint's enrichment tensors (whitening mean and
    projection), the frozen stage that X depends on.

    Inputs: checkpoint (a latest/ directory).
    Output: hex digest. Side effects: reads encoder.pt.
    Exceptions: OSError; KeyError without enrichment tensors.

    Example:
        >>> len(enrichment_digest(Path("data/runs/.../latest")))
        64
    """
    state = torch.load(checkpoint / "encoder.pt", map_location="cpu", weights_only=True)
    return _digest_of(state)


@torch.no_grad()
def embed(encoder: LoadedEncoder, x: torch.Tensor) -> torch.Tensor:
    """Embeddings of canonical X rows for one encoder.

    Inputs: encoder, x (float32 [n, 768] on the head's device).
    Output: float32 [n, D]. Side effects: none. Exceptions: none.

    Example:
        >>> embed(frozen, x).shape == x.shape
        True
    """
    spec, head = encoder.spec, encoder.head
    if head is None:
        return x
    if spec.kind == EncoderKind.TAP:
        assert spec.tap_blocks is not None
        hidden = head.input_projection(x)
        for block in head.blocks[: spec.tap_blocks]:
            hidden = block(hidden)
        return torch.nn.functional.layer_norm(hidden, hidden.shape[1:])
    output = head(x)
    if spec.kind == EncoderKind.CONCAT:
        return torch.cat(
            [
                torch.nn.functional.normalize(x, dim=1),
                torch.nn.functional.normalize(output, dim=1),
            ],
            dim=1,
        )
    return output


def iterate_loaded(
    specs: list[EncoderSpec], reference_enrichment: str, device: torch.device
) -> Iterator[LoadedEncoder]:
    """Load each spec in turn (one head in memory at a time).

    Inputs: specs, reference_enrichment, device.
    Output: iterator of LoadedEncoder. Side effects: as load_encoder.
    Exceptions: as load_encoder.

    Example:
        >>> next(iterate_loaded(specs, digest, device)).spec.label
        'frozen_mean'
    """
    for spec in specs:
        yield load_encoder(spec, reference_enrichment, device)


def _checkpoint_head(
    checkpoint: Path, reference_enrichment: str, device: torch.device
) -> ResidualMlpEmbeddingHead:
    """Private helper - single consumer is load_encoder. The head rebuilt
    from model_spec.yaml with the head's weights from encoder.pt."""
    model = yaml.safe_load((checkpoint / "model_spec.yaml").read_text())["model"]
    if model["embedding_head"] != "residual_mlp":
        raise ValueError(
            f"{checkpoint}: head {model['embedding_head']!r} is not residual_mlp"
        )
    state = torch.load(checkpoint / "encoder.pt", map_location="cpu", weights_only=True)
    if _digest_of(state) != reference_enrichment:
        raise ValueError(f"{checkpoint}: enrichment differs from the reference X's")
    head = ResidualMlpEmbeddingHead(
        POOLED_WIDTH,
        int(model["card_embedding_size"]),
        hidden_dim=int(model["mlp_hidden_dim"]),
        num_blocks=int(model["mlp_num_blocks"]),
    )
    head_state = {
        key[len(_HEAD_PREFIX) :]: value
        for key, value in state.items()
        if key.startswith(_HEAD_PREFIX)
    }
    head.load_state_dict(head_state)
    del state
    return head.to(device).eval()


def _block_count(checkpoint: Path) -> int:
    """Private helper - single consumer is population_specs."""
    model = yaml.safe_load((checkpoint / "model_spec.yaml").read_text())["model"]
    return int(model["mlp_num_blocks"])


def _digest_of(state: dict[str, torch.Tensor]) -> str:
    """Private helper - consumers are enrichment_digest and
    _checkpoint_head."""
    digest = hashlib.sha256()
    for key in sorted(k for k in state if k.startswith(_ENRICHMENT_PREFIX)):
        digest.update(key.encode())
        digest.update(state[key].float().cpu().numpy().tobytes())
    return digest.hexdigest()

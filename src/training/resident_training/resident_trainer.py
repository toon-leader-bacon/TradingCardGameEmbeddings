"""ResidentTrainer: the outer loop over BatchSources.

Only the model's embedding head trains (AdamW, head_lr, weight_decay),
on X rows gathered on the device, in fp32 (X is fp16; the head's input is
cast up, as the prototype did), so no loss scaler and no per-step host
read is needed. The frozen stages stay on the device, unused.

Per round: steps_per_round steps, each from one source whose index was
drawn up front on the CPU from the diet weights (seeded per round, so
picking a step's source reads no device value); per-source train loss
and baseline accumulate on the device and are read every log_every
steps and at round end (rule 1). After the round: a fixed-seed TEST
loss per source, the RoundScorer's scores when the run has one (TEST
decks and TEST-tier cards of every trained game; never VALIDATION), then
RoundRecorder writes the CSVs and checkpoints (best/ for a scored run).

Construction only validates (rule 2) and touches no file, so --check
can build the trainer; train() writes.
"""

import contextlib
import dataclasses
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Sequence

import numpy as np
import torch

from src.encoder_model.card_encoder_model import CardEncoderModel
from src.encoder_model.precision import parameter_device
from src.schema.splits import Split
from src.training.common.recording.run_sampler import RunSampler, SampledSources
from src.training.resident_training.batch_source import BatchSource
from src.training.resident_training.losses import LossValue
from src.training.resident_training.sampling import TrainingBatch
from src.training.resident_training.step_timing import (
    StepPhase,
    StepTimer,
    TimingWindow,
    append_timing_row,
    merged_windows,
)
from src.training.resident_training.resident_config import ResidentRunConfig
from src.training.resident_training.round_scorer import RoundScorer
from src.training.resident_training.round_records import (
    SAMPLES_FILE,
    RoundRecord,
    RoundRecorder,
    SourceLoss,
)

_logger = logging.getLogger(__name__)

# Stream labels mixed into each seed (np.random.SeedSequence((seed, label,
# ...))), so the diet draws, the TRAIN batches and the fixed TEST batches
# never replay one another's streams, within a run or across seeds
_DIET_STREAM = 1
_TRAIN_STREAM = 2
_TEST_STREAM = 3


class ResidentTrainer:
    """Trains config.model's embedding head over the sources."""

    def __init__(
        self,
        config: ResidentRunConfig,
        sources: Sequence[BatchSource],
        model: CardEncoderModel,
        scorer: RoundScorer | None = None,
    ) -> None:
        """Validate only (rule 2); touch no file.

        Inputs: config (model: the spec recorded in model_spec.yaml, its
            stats_path the run directory's copy), sources (one per
            config.sources entry, same order, on config.device), model
            (built from config.model, on config.device), scorer (the
            run's RoundScorer, round_scorer_of; None for an unscored run).
        Output: none.
        Side effects: none.
        Exceptions: ValueError if the sources' names are not exactly
            config.sources' names in order, their weights sum to 0, the
            model is not on config.device, or the scorer's spec is not
            config.scoring (a scorer without an `evaluation:` block, or a
            block without a scorer).

        Example:
            >>> ResidentTrainer(config, sources, model)
        """
        _require_sources_match(config, sources)
        _require_model_on(model, config.device)
        _require_scorer_matches(config, scorer)
        self._scorer = scorer
        self._config = config
        self._sources = tuple(sources)
        self._model = model
        self._head = model.card_pipeline.embedding_head
        self._recorder = RoundRecorder(
            config.run_directory,
            config.model,
            config.holdout,
            config.recording.keep_round_encoders,
        )
        # Optimizer steps taken (a host int; samples.csv reads it)
        self._steps = 0
        # One preallocated "not clipped" flag, so a step without clipping
        # builds no tensor
        self._not_clipped = torch.zeros((), dtype=torch.bool, device=config.device)
        # Host phase times and CUDA events, read only at window boundaries;
        # a window ends at a log_every multiple or a round's end
        self._timer = StepTimer(
            config.device,
            min(config.recording.log_every, config.rounds.steps_per_round),
        )

    def train(self) -> list[RoundRecord]:
        """Run every round; record each.

        Inputs: none. Output: one RoundRecord per round.
        Side effects: trains the head in place; writes rounds.csv,
            round_totals.csv, samples.csv and the checkpoints under
            config.run_directory (which the script created); logs progress.
        Exceptions: whatever a step or the recorder raises (an OOM, an
            OSError).

        Example:
            >>> records = ResidentTrainer(config, sources, model).train()
            >>> records[-1].test_loss_by_source["mtg.decks"].normalized
            0.41
        """
        result: list[RoundRecord] = []
        config = self._config
        optimizer = _head_optimizer(self._head, config)
        generator = _device_generator(config.device, config.seed, _TRAIN_STREAM)
        started = time.monotonic()

        # Each round: train, score TEST, record; samples.csv runs throughout
        with _running_sampler(config.run_directory, self._model, self._steps_done):
            for round_index in range(config.rounds.max_rounds):
                # The round's train sums and time first, so TEST scoring
                # is not in the round's seconds
                tally = self._train_round(round_index, optimizer, generator)
                totals = tally.finish()
                record = totals.record(round_index, self._steps, self._test_losses())
                if self._scorer is not None:
                    scores = self._scorer.score(self._head)
                    record = dataclasses.replace(record, scores=scores)
                    _logger.info(
                        "round %d scores: %s = %s",
                        round_index,
                        scores.selection.name,
                        scores.selection_value,
                    )
                self._recorder.record(record, self._model, time.monotonic() - started)
                _log_round(record)
                result.append(record)
        return result

    def _steps_done(self) -> int:
        """Private helper - consumer is train (handed to samples.csv).
        Inputs: none. Output: optimizer steps taken so far (a host int).
        Side effects: none. Exceptions: none."""
        return self._steps

    def _train_round(
        self,
        round_index: int,
        optimizer: torch.optim.Optimizer,
        generator: torch.Generator,
    ) -> "_RoundTally":
        """Private helper - single consumer is train. One round of steps.

        Inputs: round_index, optimizer, generator (the TRAIN draws').
        Output: _RoundTally (device sums, read by its finish()).
        Side effects: steps the head; logs every log_every steps.
        Exceptions: as train.
        """
        config, sources = self._config, self._sources
        result = _RoundTally([source.name for source in sources], config.device)
        choices = diet_choices(
            [source.weight for source in sources],
            config.rounds.steps_per_round,
            config.seed,
            round_index,
        )
        total_steps = config.rounds.total_steps
        windows: list[TimingWindow] = []
        self._head.train()

        # Each step: the scheduled rate, one source's step, the device sums
        for source_index in choices.tolist():
            multiplier = config.schedule.multiplier(self._steps, total_steps)
            learning_rate = config.optimizer.head_lr * multiplier
            value, clipped = self._step(
                source_index, learning_rate, optimizer, generator
            )
            result.add(source_index, value, clipped, learning_rate)
            self._steps += 1
            if self._steps % config.recording.log_every == 0:
                # Timing first: its wait is then the window's own backlog
                self._close_timing_window(round_index, windows)
                result.log_progress(self._steps)

        # The round's last window, then its timing summary
        self._close_timing_window(round_index, windows)
        if windows:
            _logger.info(
                "round %d timing: %s", round_index, merged_windows(windows).summary()
            )
        return result

    def _close_timing_window(
        self, round_index: int, windows: list[TimingWindow]
    ) -> None:
        """Private helper - single consumer is _train_round. Close the
        timer's window (one wait on the device, at a boundary), write its
        timing.csv row, log it, and keep it for the round's summary.

        Inputs: round_index, windows (the round's so far; appended to).
        Output: none. Side effects: appends to timing.csv; logs.
        Exceptions: OSError.
        """
        window = self._timer.close_window()
        if window is None:
            return
        append_timing_row(self._config.run_directory, round_index, window)
        _logger.info(
            "steps %d-%d timing: %s",
            window.first_step + 1,
            window.first_step + window.steps,
            window.summary(),
        )
        windows.append(window)

    def _step(
        self,
        source_index: int,
        learning_rate: float,
        optimizer: torch.optim.Optimizer,
        generator: torch.Generator,
    ) -> tuple[LossValue, torch.Tensor]:
        """Private helper - single consumer is _train_round. Draw, gather,
        forward (fp32), loss, backward, optional clip, optimizer step at
        learning_rate. No host read.

        Inputs: source_index, learning_rate (the schedule's, for this
            step), optimizer, generator.
        Output: (the step's LossValue, detached; a bool device scalar,
            True when the gradient was clipped: clip_grad_norm_'s norm >
            max_grad_norm, or one preallocated False when clipping is off,
            never a new tensor per step).
        Side effects: updates the head and optimizer state.
        Exceptions: as train.
        """
        source, timer = self._sources[source_index], self._timer
        max_grad_norm = self._config.optimizer.max_grad_norm
        timer.step_started()

        # Draw, then forward: X's rows (fp16) cast up for the fp32 head
        batch = source.draw(Split.TRAIN, generator)
        timer.phase_done(StepPhase.DRAW)
        value = self._scored(source, batch)
        timer.phase_done(StepPhase.FORWARD)

        # Backward and step; the clip's norm stays on the device
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        value.loss.backward()
        clipped = self._not_clipped
        if max_grad_norm is not None:
            norm = torch.nn.utils.clip_grad_norm_(
                self._head.parameters(), max_grad_norm
            )
            clipped = norm > max_grad_norm
        timer.phase_done(StepPhase.BACKWARD)
        optimizer.step()
        timer.phase_done(StepPhase.OPTIMIZER)
        timer.step_finished(batch.rows.shape[0])
        return LossValue(value.loss.detach(), value.baseline.detach()), clipped

    def _scored(self, source: BatchSource, batch: TrainingBatch) -> LossValue:
        """Private helper - consumers are _step and _test_losses. The
        head's forward on the batch's X rows, cast from fp16 up to the
        head's fp32 (the one place the cast rule lives), then the loss.

        Inputs: source, batch (source's). Output: LossValue.
        Side effects: autograd, when enabled. Exceptions: none per step.
        """
        return source.loss(self._head(source.features_of(batch).float()), batch)

    def _test_losses(self) -> dict[str, SourceLoss]:
        """Private helper - single consumer is train. Each source's mean
        loss and baseline over test_batches_per_source TEST batches drawn
        from a generator re-seeded from (seed, _TEST_STREAM) for every
        source, so every round scores the same batches. No grad, the head
        in eval mode, restored after.

        Inputs: none. Output: name -> SourceLoss.
        Side effects: one host read per source. Exceptions: as train.
        """
        result: dict[str, SourceLoss] = {}
        config = self._config
        batches = config.rounds.test_batches_per_source
        was_training = self._head.training
        self._head.eval()
        try:
            with torch.no_grad():
                for source in self._sources:
                    # The same TEST batches every round
                    generator = _device_generator(
                        config.device, config.seed, _TEST_STREAM
                    )
                    sums = torch.zeros(2, device=config.device)
                    for _ in range(batches):
                        value = self._scored(source, source.draw(Split.TEST, generator))
                        sums += torch.stack([value.loss, value.baseline])
                    loss, baseline = (sums / batches).tolist()
                    result[source.name] = SourceLoss(loss, baseline)
        finally:
            self._head.train(was_training)
        return result


class _RoundTally:
    """Private: one round's running sums, on the device, read once.

    Per source: loss and baseline sums, held as a Python list of 0-d
    device tensors, so a step adds with `sums[i] += value` (i a host int
    from the diet choices) and never builds an index tensor (a
    host-to-device copy, a sync per step); step counts are host ints. Also
    the sum of each step's loss / baseline and the clipped-step count,
    both 0-d device tensors.
    """

    def __init__(self, source_names: Sequence[str], device: torch.device) -> None:
        """Inputs: source_names (BatchSource order), device. Output: none.
        Side effects: allocates the sums; starts the round's clock.
        Exceptions: none."""
        self._names = tuple(source_names)
        self._loss_sums = [torch.zeros((), device=device) for _ in self._names]
        self._baseline_sums = [torch.zeros((), device=device) for _ in self._names]
        self._steps_by_source = [0] * len(self._names)
        self._normalized_sum = torch.zeros((), device=device)
        self._clipped = torch.zeros((), dtype=torch.int64, device=device)
        self._steps = 0
        self._learning_rate = 0.0
        self._started = time.monotonic()

    def add(
        self,
        source_index: int,
        value: LossValue,
        clipped: torch.Tensor,
        learning_rate: float,
    ) -> None:
        """Accumulate one step on the device. Inputs: source_index, value,
        clipped, learning_rate (host float, the step's). Output: none.
        Side effects: updates the sums (no host read). Exceptions: none."""
        loss, baseline = value.loss, value.baseline
        self._loss_sums[source_index].add_(loss)
        self._baseline_sums[source_index].add_(baseline)
        # A zero baseline (nothing to learn) counts as "learned nothing"
        ratio = torch.where(baseline > 0, loss / baseline, torch.ones_like(loss))
        self._normalized_sum.add_(ratio)
        self._clipped.add_(clipped)
        self._steps_by_source[source_index] += 1
        self._steps += 1
        self._learning_rate = learning_rate

    def log_progress(self, global_step: int) -> None:
        """Log the round's mean normalized train loss so far.
        Inputs: global_step (steps taken, all rounds). Output: none.
        Side effects: one host read; logs one line. Exceptions: none."""
        mean = self._normalized_sum.item() / max(1, self._steps)
        _logger.info(
            "step %d: normalized train loss %.4f this round, lr %.3g",
            global_step,
            mean,
            self._learning_rate,
        )

    def finish(self) -> "_RoundTotals":
        """Read the sums once (waiting for the round's last step) and stop
        the round's clock.

        Inputs: none. Output: _RoundTotals (host values).
        Side effects: one host read. Exceptions: none.
        """
        count = len(self._names)
        values = torch.stack(
            [
                *self._loss_sums,
                *self._baseline_sums,
                self._normalized_sum,
                self._clipped.float(),
            ]
        ).tolist()
        losses, baselines = values[:count], values[count : 2 * count]
        normalized_sum, clipped = values[-2], values[-1]

        # A source the diet never drew this round has no train loss
        train_losses = {
            name: SourceLoss(losses[i] / steps, baselines[i] / steps)
            for i, (name, steps) in enumerate(zip(self._names, self._steps_by_source))
            if steps
        }
        return _RoundTotals(
            seconds=time.monotonic() - self._started,
            learning_rate=self._learning_rate,
            train_loss_by_source=train_losses,
            normalized_train_loss=normalized_sum / max(1, self._steps),
            clipped_steps=int(clipped),
        )


@dataclass(frozen=True)
class _RoundTotals:
    """Private: a finished round's train side, on the host (see
    RoundRecord's fields of the same names; seconds is training only)."""

    seconds: float
    learning_rate: float
    train_loss_by_source: dict[str, SourceLoss]
    normalized_train_loss: float
    clipped_steps: int

    def record(
        self, round_index: int, global_step: int, test_losses: dict[str, SourceLoss]
    ) -> RoundRecord:
        """The round's record: these totals plus its TEST losses.
        Inputs: round_index, global_step (steps taken, all rounds),
            test_losses. Output: RoundRecord. Side effects: none.
        Exceptions: none."""
        return RoundRecord(
            round_index=round_index,
            steps=global_step,
            seconds=self.seconds,
            learning_rate=self.learning_rate,
            train_loss_by_source=self.train_loss_by_source,
            normalized_train_loss=self.normalized_train_loss,
            test_loss_by_source=test_losses,
            clipped_steps=self.clipped_steps,
        )


def diet_choices(
    weights: Sequence[float], steps: int, seed: int, round_index: int
) -> np.ndarray:
    """A round's source index for every step, drawn up front on the CPU in
    proportion to weights, from a generator seeded by (seed, _DIET_STREAM,
    round_index):
    the same diet for the same config, and no device read per step.

    Inputs: weights (one per source, >= 0, sum > 0), steps, seed,
        round_index.
    Output: int64 [steps].
    Side effects: none. Exceptions: none.

    Example:
        >>> np.bincount(diet_choices([1.0, 3.0], 10_000, 0, 0)) / 10_000
        array([0.25, 0.75])
    """
    probabilities = np.asarray(weights, dtype=np.float64)
    probabilities = probabilities / probabilities.sum()
    rng = np.random.default_rng(
        np.random.SeedSequence((seed, _DIET_STREAM, round_index))
    )
    return rng.choice(len(probabilities), size=steps, p=probabilities).astype(np.int64)


def _require_sources_match(
    config: ResidentRunConfig, sources: Sequence[BatchSource]
) -> None:
    """Private helper - single consumer is ResidentTrainer.__init__.
    Inputs: config, sources. Output: none. Side effects: none.
    Exceptions: ValueError for names other than config.sources' (in
        order) or a zero total weight."""
    names = [source.name for source in sources]
    expected = [source.name for source in config.sources]
    if names != expected:
        raise ValueError(f"sources {names} are not the config's {expected}")
    if sum(source.weight for source in sources) <= 0:
        raise ValueError("the sources' weights sum to 0")


def _require_scorer_matches(
    config: ResidentRunConfig, scorer: RoundScorer | None
) -> None:
    """Private helper - single consumer is ResidentTrainer.__init__.
    Inputs: config, scorer. Output: none. Side effects: none.
    Exceptions: ValueError unless scorer is None exactly when
        config.scoring is, and otherwise was built for config.scoring."""
    spec = None if scorer is None else scorer.spec
    if spec != config.scoring:
        raise ValueError(
            "the round scorer must be built for the config's evaluation: block "
            f"(scorer: {spec}, config: {config.scoring})"
        )


def _require_model_on(model: CardEncoderModel, device: torch.device) -> None:
    """Private helper - single consumer is ResidentTrainer.__init__.
    Inputs: model, device. Output: none. Side effects: none.
    Exceptions: ValueError if the head's parameters are elsewhere."""
    head_device = parameter_device(model.card_pipeline.embedding_head)
    if head_device != _indexed(device):
        raise ValueError(f"the model's head is on {head_device}, the config's {device}")


def _indexed(device: torch.device) -> torch.device:
    """Private helper - single consumer is _require_model_on. device with
    the current CUDA index filled in ("cuda" -> "cuda:0"), as a tensor's
    device reads; other devices as given.
    Inputs: device. Output: torch.device. Side effects: none.
    Exceptions: none."""
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def _head_optimizer(
    head: torch.nn.Module, config: ResidentRunConfig
) -> torch.optim.Optimizer:
    """Private helper - single consumer is ResidentTrainer.train: AdamW
    over the head's parameters (head_lr, weight_decay), fused (one kernel
    per step instead of a foreach chain: optimizer step 0.32 -> 0.12 ms
    on the 2026-11-17 profile; not bit-identical to foreach).
    Inputs: head, config. Output: AdamW. Side effects: none.
    Exceptions: none."""
    spec = config.optimizer
    return torch.optim.AdamW(
        head.parameters(), lr=spec.head_lr, weight_decay=spec.weight_decay, fused=True
    )


def _device_generator(device: torch.device, seed: int, stream: int) -> torch.Generator:
    """Private helper - consumers are ResidentTrainer.train (TRAIN
    batches, stream _TRAIN_STREAM) and _test_losses (_TEST_STREAM).
    Inputs: device, seed (the run's), stream (a label above).
    Output: a torch.Generator on device, seeded from SeedSequence((seed,
    stream)). Side effects: none. Exceptions: none."""
    state = np.random.SeedSequence((seed, stream)).generate_state(1, dtype=np.uint32)
    result = torch.Generator(device=device)
    result.manual_seed(int(state[0]))
    return result


@contextlib.contextmanager
def _running_sampler(
    run_directory: Path, model: CardEncoderModel, steps_done: Callable[[], int]
) -> Iterator[None]:
    """Private helper - single consumer is ResidentTrainer.train. A context
    manager running RunSampler (samples.csv) for the body: VRAM every
    10 s, the feature cache's totals, and the steps run so far. A sampler
    that fails to start is logged and skipped: sampling never stops a run.

    Inputs: run_directory, model (its feature_cache_stats), steps_done.
    Output: a context manager.
    Side effects: starts and stops the sampler thread; writes samples.csv.
    Exceptions: whatever the body raises (the sampler is still stopped).
    """
    started = time.monotonic()
    sampler = RunSampler(
        run_directory / SAMPLES_FILE,
        SampledSources(
            seconds_since_open=lambda: time.monotonic() - started,
            cache_stats=model.feature_cache_stats,
            steps_attempted=steps_done,
        ),
    )
    try:
        sampler.start()
    except Exception:  # sampling must never stop a run
        _logger.warning("run sampler did not start; training without it", exc_info=True)
    try:
        yield
    finally:
        sampler.stop()


def _log_round(record: RoundRecord) -> None:
    """Private helper - single consumer is ResidentTrainer.train.
    Inputs: record. Output: none. Side effects: logs one summary line per
    source and one total. Exceptions: none."""
    for name, test in record.test_loss_by_source.items():
        train = record.train_loss_by_source.get(name)
        train_text = "not drawn" if train is None else _loss_text(train)
        _logger.info(
            "round %d %s: train %s, test %s",
            record.round_index,
            name,
            train_text,
            _loss_text(test),
        )
    _logger.info(
        "round %d: %d steps, %.1f s, lr %.3g, normalized train loss %.4f, "
        "%d clipped",
        record.round_index,
        record.steps,
        record.seconds,
        record.learning_rate,
        record.normalized_train_loss,
        record.clipped_steps,
    )


def _loss_text(value: SourceLoss) -> str:
    """Private helper - single consumer is _log_round. "1.234 (0.56x)".
    Inputs: value. Output: str. Side effects: none. Exceptions: none."""
    normalized = value.normalized
    ratio = "n/a" if normalized is None else f"{normalized:.3f}x"
    return f"{value.loss:.4f} ({ratio})"

"""StepProgram: one training step over a StepInput, every dojo's lessons
in it (plans/archive/step_program.md, component 7; build steps 4 and 5: called
eagerly, or captured and replayed by step_graph.py's StepGraph).

run: the batch assembled from the device set's arrays -> the model's card
embeddings -> the grader of each bank with lessons this step (run's and
score's dojos, the manifest's lesson_dojos; every bank when None, the
fixed shape graph capture needs) over its lesson block -> each
dojo's ratio value / max(baseline, floor) (today's normalisation) -> the
total over the dojos with lessons (weight times ratio under loss
weighting, the raw value without, as TrainingStep) -> backward -> clip
over the encoder and the banks -> the encoder's fused AdamW and the
banks' masked AdamW (BankAdamW, built here over the program's own
banks), both skipped on the device when the step is non-finite
(found_inf). The learning rates are the StepInput's (ENCODER_RATE,
HEAD_RATE). Nothing in run reads the device or copies from the host;
tallies() hands back the last step's detached per-dojo values, for the
ledger to read once per log window. A trained head is reset through
bank_optimizer().reset_head, which clears its optimizer state too.
"""

from dataclasses import dataclass
from typing import Callable, Collection, Mapping, NamedTuple

import torch
from torch import Tensor

from src.dojos.resident.grader_registry import grader_of
from src.dojos.resident.graders import DojoTallies, Grader
from src.dojos.resident.head_banks import HeadBank, HeadBanks
from src.encoder_model.chunked.chunked_card_model import ChunkedCardModel
from src.training.loss_weighting import LossWeighting, baseline_floor_of
from src.training.resident.bank_optimizers import BankAdamW
from src.training.resident.step_ranges import StepRange, bank_range, step_range
from src.utils.chunk_mods.planned_assembly import PlannedAssembler
from src.utils.step_planning.step_input import GraderName, StepInput, StepShape

# StepInput.learning_rates' entries
ENCODER_RATE = 0
HEAD_RATE = 1


@dataclass(frozen=True, eq=False)
class ProgramAssembly:
    """The step's batch assembly: assembler (over the run's X) and
    generator (the vector edits' draws, on X's device)."""

    assembler: PlannedAssembler
    generator: torch.Generator


@dataclass(frozen=True)
class ProgramLoss:
    """How dojo values become the step's loss: weights (dojo -> loss
    weight; None: the raw values, the raw-loss control), floor (the
    baseline floor), max_grad_norm. Build it with of, so the floor is
    the weighting's."""

    weights: Mapping[str, float] | None
    floor: float
    max_grad_norm: float

    @classmethod
    def of(cls, weighting: LossWeighting | None, max_grad_norm: float) -> "ProgramLoss":
        """weighting's loss (its weights and baseline_floor_of it).

        Inputs: weighting, max_grad_norm. Output: ProgramLoss.
        Side effects: none. Exceptions: none.

        Example:
            >>> ProgramLoss.of(None, 1.0).floor
            0.05
        """
        weights = None if weighting is None else dict(weighting.weights)
        return cls(weights, baseline_floor_of(weighting), max_grad_norm)


@dataclass(frozen=True, eq=False)
class ProgramLearning:
    """How the step learns: encoder (the model's fused AdamW over all its
    trainable parameters; None when the phase freezes the model, every
    parameter then without grad), loss, banks (BankAdamW's factory over
    the program's banks: its betas, eps and decay)."""

    encoder: torch.optim.Optimizer | None
    loss: ProgramLoss
    banks: Callable[[HeadBanks], BankAdamW] = BankAdamW


@dataclass(frozen=True, eq=False)
class StepTallies:
    """One step's per-dojo results, detached, on the device, in the
    banks' order (each bank's dojos in head order).

    dojos: their names. values, baselines, normalized: float [n].
    counted: bool [n] (the dojo had lessons). finite: bool [n].
    failed: bool scalar (the step was skipped).
    """

    dojos: tuple[str, ...]
    values: Tensor
    baselines: Tensor
    normalized: Tensor
    counted: Tensor
    finite: Tensor
    failed: Tensor


class _GradedBank(NamedTuple):
    """A bank with its grader and its dojos' loss weights (float32 [H] on
    the device, None without loss weighting)."""

    bank: HeadBank
    grader: Grader
    weights: Tensor | None


class StepProgram:
    """The step program: run one StepInput's step (called eagerly, or
    captured by a StepGraph: held runs, its generator, capturable)."""

    def __init__(
        self,
        model: ChunkedCardModel,
        assembly: ProgramAssembly,
        banks: HeadBanks,
        shape: StepShape,
        learning: ProgramLearning,
        scoring_shape: StepShape | None = None,
    ) -> None:
        """Inputs: model, assembly, banks (one per lesson block of shape,
            on the assembler's device), shape (every trained StepInput's),
            learning, scoring_shape (every scored StepInput's, its blocks
            shape's; None: shape).
        Output: none. Side effects: builds the banks' optimizer; copies
            the loss weights to the device once.
        Exceptions: ValueError when banks and shape's (or scoring_shape's)
            blocks differ, the
            encoder optimizer does not hold exactly the model's trainable
            parameters, or there is none while a parameter wants grad;
            UnknownGrader as grader_of.

        Example:
            >>> program = StepProgram(model, assembly, banks, shape, learning)
        """
        # Validate: banks and blocks pair up; the encoder is the model's
        named = {bank.shape.name for bank in banks}
        scoring_shape = shape if scoring_shape is None else scoring_shape
        for blocks in (shape.lessons, scoring_shape.lessons):
            if named != set(blocks):
                raise ValueError(
                    f"banks {sorted(named)} and lesson blocks {sorted(blocks)} differ"
                )
        _require_encoder_of(model, learning.encoder)
        device = assembly.assembler.device
        self._model = model
        self._assembly = assembly
        self._shape = shape
        self._scoring_shape = scoring_shape
        self._learning = learning
        self._device = device
        self._banks = banks
        self._bank_optimizer = learning.banks(banks)
        self._graded = {
            bank.shape.name: _GradedBank(
                bank, grader_of(bank.shape), _dojo_weights(bank, learning.loss, device)
            )
            for bank in banks
        }
        self._bank_of = {dojo: bank.shape.name for bank in banks for dojo in bank.dojos}
        self._without_lessons = {
            bank.shape.name: _without_lessons(bank.head_count, device) for bank in banks
        }
        self._tallies: StepTallies | None = None

    def run(
        self,
        inputs: StepInput,
        dojos: Collection[str] | None = None,
        held: bool = False,
    ) -> None:
        """One step: forward, the graders, backward, clip, both
        optimizers (skipped on the device when non-finite, or when held).
        The tallies are kept only when the call returns.

        Inputs: inputs (a device set of shape, readable on the current
            stream), dojos (the dojos with lessons in inputs, its
            manifest's lesson_dojos: only their banks are graded and
            stepped, the rest tally as without lessons, as grading their
            empty blocks would; None grades every bank, the fixed shape
            graph capture needs), held (skip both optimizers as for a
            non-finite step: weights, moments and step counts unchanged;
            a graph's warm-up). Output: none.
        Side effects: updates the model's and banks' weights and optimizer
            state; clears gradients; advances the generator; keeps the
            step's tallies.
        Exceptions: ValueError for inputs of another shape or an empty
            dojos; KeyError for a dojo in no bank; whatever the model or
            a grader raises.

        Example:
            >>> program.run(device_set, manifest.lesson_dojos())
        """
        _require_shape(inputs, self._shape, "trains")
        graded = self._graded_step(inputs, self._assembly.generator, dojos)

        # The step's loss over the dojos with lessons; backward and clip
        with step_range(StepRange.LOSS):
            total, normalized = self._total(graded)
        with step_range(StepRange.BACKWARD):
            total.backward()
        with step_range(StepRange.CLIP):
            norm = torch.nn.utils.clip_grad_norm_(
                self._stepped_parameters(), self._learning.loss.max_grad_norm
            )
            failed = ~(torch.isfinite(total) & torch.isfinite(norm))
            if held:
                failed = torch.ones_like(failed)

        # Both optimizers, skipped on the device when failed
        self._step_optimizers(inputs, graded, failed)
        with step_range(StepRange.TALLIES):
            self._tallies = self._tallies_of(graded, normalized, failed)

    def score(
        self,
        inputs: StepInput,
        generator: torch.Generator,
        dojos: Collection[str] | None = None,
    ) -> StepTallies:
        """A scoring step: the same forward and graders under no_grad, no
        backward, no optimizer (the model's mode is the caller's).

        Inputs: inputs (a device set of scoring_shape), generator (the
            vector edits' value draws: a scoring pass's own, so scoring
            draws the same every round), dojos (as run's). Output: its StepTallies
            (failed False: a scoring step trains nothing; finite per
            dojo). Side effects: advances generator.
        Exceptions: as run.

        Example:
            >>> program.score(device_set, draws.device, manifest.lesson_dojos()).values
        """
        _require_shape(inputs, self._scoring_shape, "scores")
        with torch.no_grad():
            graded = self._graded_step(inputs, generator, dojos)
            _, normalized = self._total(graded)
            failed = torch.zeros((), dtype=torch.bool, device=self._device)
            return self._tallies_of(graded, normalized, failed)

    @property
    def generator(self) -> torch.Generator:
        """The vector edits' generator (a graph registers it).
        Inputs: none. Output: torch.Generator. Side effects: none.
        Exceptions: none."""
        return self._assembly.generator

    def make_capturable(self) -> None:
        """The encoder's fused AdamW made capturable (graph capture needs
        it); nothing for a frozen encoder.

        Inputs: none. Output: none.
        Side effects: the encoder's param groups. Exceptions: none.

        Example:
            >>> program.make_capturable()
        """
        encoder = self._learning.encoder
        if encoder is None:
            return
        for group in encoder.param_groups:
            group["capturable"] = True

    def clear_gradients(self) -> None:
        """Drop every gradient the model and the banks hold (after a step
        that raised mid-way; run clears its own).

        Inputs: none. Output: none. Side effects: gradients set to None.
        Exceptions: none.

        Example:
            >>> program.clear_gradients()
        """
        self._model.zero_grad(set_to_none=True)
        self._bank_optimizer.zero_grad()

    def tallies(self) -> StepTallies:
        """The last run's tallies.

        Inputs: none. Output: StepTallies. Side effects: none.
        Exceptions: RuntimeError before the first run.

        Example:
            >>> program.tallies().values
        """
        if self._tallies is None:
            raise RuntimeError("no step has run")
        return self._tallies

    def bank_optimizer(self) -> BankAdamW:
        """The banks' optimizer (reset_head goes through it).

        Inputs: none. Output: BankAdamW. Side effects: none.
        Exceptions: none.

        Example:
            >>> program.bank_optimizer().reset_head(bank, "rarity.mtg")
        """
        return self._bank_optimizer

    def _graded_step(
        self,
        inputs: StepInput,
        generator: torch.Generator,
        dojos: Collection[str] | None,
    ) -> dict[GraderName, DojoTallies]:
        """inputs' card embeddings, then the grading of each named dojo's
        bank's block (every bank's when dojos is None).

        Private helper - consumers are run and score.
        Inputs: inputs, generator (the vector edits'), dojos (as run's).
        Output: name -> DojoTallies, the graded banks' only.
        Side effects: advances generator; autograd when enabled.
        Exceptions: ValueError for an empty dojos (a step with nothing to
            grade); KeyError for a dojo in no bank.
        """
        if dojos is not None and not dojos:
            raise ValueError("a step graded for no dojo has nothing to grade")
        names = (
            set(self._graded)
            if dojos is None
            else {self._bank_of[dojo] for dojo in dojos}
        )
        with step_range(StepRange.ASSEMBLE):
            planned = self._assembly.assembler.assembled_arrays(inputs.batch, generator)
        with step_range(StepRange.ENCODER):
            embeddings = self._model(planned.batch, planned.groups)

        # Each named bank's grading, a profiler range of its own
        result: dict[GraderName, DojoTallies] = {}
        with step_range(StepRange.GRADE):
            for name, part in self._graded.items():
                if name not in names:
                    continue
                with bank_range(name):
                    result[name] = part.grader.grade(
                        part.bank, inputs.lessons[name], embeddings, inputs.batch
                    )
        return result

    def _total(
        self, graded: Mapping[GraderName, DojoTallies]
    ) -> tuple[Tensor, dict[GraderName, Tensor]]:
        """The step's total and each bank's normalized ratios (detached).

        Private helper - consumers are run and score.
        Inputs: graded (by bank). Output: (scalar total, name -> [H]).
        Side effects: none beyond autograd. Exceptions: none.
        """
        floor = self._learning.loss.floor
        total = torch.zeros((), device=self._device)
        normalized: dict[GraderName, Tensor] = {}
        for name, tallies in graded.items():
            counted = tallies.weights > 0
            ratios = tallies.values / tallies.baselines.detach().clamp(min=floor)
            weights = self._graded[name].weights
            terms = tallies.values if weights is None else weights * ratios
            total = total + torch.where(counted, terms, 0.0).sum()
            normalized[name] = ratios.detach()
        return total, normalized

    def _tallies_of(
        self,
        graded: Mapping[GraderName, DojoTallies],
        normalized: Mapping[GraderName, Tensor],
        failed: Tensor,
    ) -> StepTallies:
        """Every bank's per-head tallies, concatenated in the banks' order,
        detached; a bank the step did not grade tallies as one without
        lessons (zeros, finite).

        Private helper - consumers are run and score.
        Inputs: graded and normalized (the graded banks'), failed.
        Output: StepTallies. Side effects: none. Exceptions: none.
        """
        rows = [
            (
                (graded[bank.shape.name], normalized[bank.shape.name])
                if bank.shape.name in graded
                else self._without_lessons[bank.shape.name]
            )
            for bank in self._banks
        ]
        return StepTallies(
            dojos=tuple(dojo for bank in self._banks for dojo in bank.dojos),
            values=torch.cat([tallies.values.detach() for tallies, _ in rows]),
            baselines=torch.cat([tallies.baselines.detach() for tallies, _ in rows]),
            normalized=torch.cat([ratios for _, ratios in rows]),
            counted=torch.cat([tallies.weights > 0 for tallies, _ in rows]),
            finite=torch.cat([tallies.finite for tallies, _ in rows]),
            failed=failed.detach(),
        )

    def _stepped_parameters(self) -> list[torch.nn.Parameter]:
        """The model's trainable parameters and every trained bank's (an
        ungraded bank's have no gradient; clipping skips them).

        Private helper - single consumer is run.
        Inputs: none. Output: list. Side effects: none. Exceptions: none.
        """
        result = [p for p in self._model.parameters() if p.requires_grad]
        result.extend(self._bank_optimizer.parameters())
        return result

    def _step_optimizers(
        self,
        inputs: StepInput,
        graded: Mapping[GraderName, DojoTallies],
        failed: Tensor,
    ) -> None:
        """The encoder's fused AdamW at the inputs' encoder rate (found_inf
        = failed), the banks' masked AdamW at the head rate, then every
        gradient cleared (the model's directly).

        Private helper - single consumer is run.
        Inputs: inputs, graded (the graded banks'), failed (bool scalar).
        Output: none.
        Side effects: optimizer steps; clears gradients. Exceptions: none.
        """
        encoder = self._learning.encoder
        with step_range(StepRange.ENCODER_OPTIMIZER):
            if encoder is not None:
                for group in encoder.param_groups:
                    group["lr"] = inputs.learning_rates[ENCODER_RATE]
                # Fused AdamW reads found_inf: a 1.0 skips the step, weights and state alike
                setattr(encoder, "found_inf", failed.float())
                encoder.step()
            self._model.zero_grad(set_to_none=True)
        # Only the graded banks move (BankAdamW skips the rest)
        with step_range(StepRange.BANK_OPTIMIZER):
            moved = {name: tallies.weights > 0 for name, tallies in graded.items()}
            self._bank_optimizer.step(moved, inputs.learning_rates[HEAD_RATE], failed)
            self._bank_optimizer.zero_grad()


def _require_encoder_of(
    model: ChunkedCardModel, encoder: torch.optim.Optimizer | None
) -> None:
    """Refuse an encoder optimizer over other parameters than model's
    trainable ones, or none while a model parameter wants grad.

    Private helper - single consumer is StepProgram.__init__.
    Inputs: model, encoder. Output: none. Side effects: none.
    Exceptions: ValueError.
    """
    trainable = {id(p) for p in model.parameters() if p.requires_grad}
    if encoder is None:
        if trainable:
            raise ValueError(
                "no encoder optimizer, yet the model's parameters want grad"
            )
        return
    held = {id(p) for group in encoder.param_groups for p in group["params"]}
    if held != trainable:
        raise ValueError(
            "the encoder optimizer does not hold the model's trainable parameters"
        )


def _dojo_weights(
    bank: HeadBank, loss: ProgramLoss, device: torch.device
) -> Tensor | None:
    """bank's dojos' loss weights, float32 [H] on device (1.0 for an
    unlisted dojo), None without loss weighting.

    Private helper - single consumer is StepProgram.__init__.
    Inputs: bank, loss, device. Output: Tensor or None.
    Side effects: one host-to-device copy. Exceptions: none.
    """
    if loss.weights is None:
        return None
    values = [loss.weights.get(dojo, 1.0) for dojo in bank.dojos]
    return torch.tensor(values, dtype=torch.float32, device=device)


def _without_lessons(heads: int, device: torch.device) -> tuple[DojoTallies, Tensor]:
    """An ungraded bank's tallies and normalized ratios: what grading its
    empty block gives (zero values, baselines and weights; finite).

    Private helper - single consumer is StepProgram._tallies_of.
    Inputs: heads (the bank's H), device. Output: (DojoTallies, [H] zeros).
    Side effects: none. Exceptions: none.
    """
    zeros = torch.zeros(heads, device=device)
    finite = torch.ones(heads, dtype=torch.bool, device=device)
    return DojoTallies(zeros, zeros, zeros, finite), zeros


def _require_shape(inputs: StepInput, shape: StepShape, doing: str) -> None:
    """Raise unless inputs are of shape (the one a program trains, or the
    one it scores).

    Private helper - consumers are StepProgram.run and StepProgram.score.
    Inputs: inputs, shape, doing ("trains" or "scores", for the message).
    Output: none. Side effects: none. Exceptions: ValueError.
    """
    if inputs.shape != shape:
        raise ValueError(f"a StepProgram {doing} StepInputs of its own shape only")

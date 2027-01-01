"""StepFeeder: the step program's planning side, inline on the training
thread (plans/archive/step_program.md, build step 4b).

It holds the run's example feeds (one per dojo), its StepPlanner, and
per step shape (training; scoring when it differs, last paragraph) one
host StepInput (pinned on a GPU) that steps are built into and the
device set the step program reads. On a CPU the two are one StepInput
(no copy). A step: a builder over the host slot (the split's
VisibleCards: the holdout check), the scheduled dojo's draw from its
feed, finish (the learning rates travel in the step), the feed moved by
the manifest, then the copy to the device set on a side stream. The copy
waits for the work already queued on the compute stream (the previous
step still reads the device set), and the compute stream waits for the
copy; the host slot is written again only once its copy is done. So the
host builds step n+1 while the device runs step n, and one device set is
enough (side streams never overlap compute on this GPU; the threaded
runway on StepInput comes with graph mode, build step 5).

Scoring steps (VALIDATION, TEST) are their own workflow: one dojo a
step, no diet shares, no backward. They are built to their own shape
(scoring_shape: B lessons a block, so a score never depends on the
training mix's budgets) into their own slot and device set, or into the
training ones when the two shapes are equal.
"""

from dataclasses import dataclass

from typing import Callable, Mapping

import torch

from src.dojos.resident.example_feed import ExampleFeed, FeedWindow
from src.schema.splits import Split
from src.utils.step_planning.step_builder import StepBuilder, StepManifest
from src.utils.step_planning.step_input import StepInput, StepShape
from src.utils.step_planning.step_planner import StepPlanner
from src.utils.step_planning.visible_cards import VisibleCards

# A scoring step's learning rates: it trains nothing
_NO_LEARNING = (0.0, 0.0)


@dataclass
class _StepSlots:
    """One shape's host slot, its device set (the slot itself on a CPU),
    and the slot's last copy (the slot is free once it is done)."""

    slot: StepInput
    device_set: StepInput
    copied: torch.cuda.Event | None = None

    @classmethod
    def allocate(cls, shape: StepShape, device: torch.device) -> "_StepSlots":
        """A slot (pinned on a GPU) and a device set of shape.

        Inputs: shape, device. Output: _StepSlots. Side effects: allocates.
        Exceptions: as StepInput.allocate.
        """
        on_gpu = device.type == "cuda"
        slot = StepInput.allocate(shape, torch.device("cpu"), pinned=on_gpu)
        device_set = StepInput.allocate(shape, device, pinned=False) if on_gpu else slot
        return cls(slot, device_set)


class StepFeeder:
    """Builds steps from the run's feeds into a host slot per step shape
    (training; scoring when its shape differs) and copies each to that
    shape's device set."""

    def __init__(
        self,
        planner: StepPlanner,
        feeds: Mapping[str, ExampleFeed],
        shape: StepShape,
        visible: Mapping[Split, VisibleCards],
        device: torch.device,
        scoring_shape: StepShape | None = None,
    ) -> None:
        """Inputs: planner (the run's), feeds (dojo name -> the feed that
            draws it), shape (every TRAIN step's), visible (each split's
            VisibleCards; TRAIN at least), device (the model's),
            scoring_shape (every scoring step's; None: shape).
        Output: none. Side effects: allocates the host slot (pinned on a
            GPU) and, on a GPU, the device set and a copy stream; a second
            slot and set for a scoring shape other than shape.
        Exceptions: ValueError without TRAIN's VisibleCards, or a feed
            registered under a dojo it does not draw.

        Example:
            >>> feeder = StepFeeder(parts.planner, feeds, shape, visible, device)
        """
        # Validate inputs
        if Split.TRAIN not in visible:
            raise ValueError("a feeder needs TRAIN's visible cards")
        for dojo, feed in feeds.items():
            if dojo not in feed.dojos:
                raise ValueError(
                    f"the feed registered for {dojo!r} draws {sorted(feed.dojos)}"
                )
        self._planner = planner
        self._feeds = dict(feeds)
        self._visible = visible
        self._training = _StepSlots.allocate(shape, device)
        self._scoring = (
            self._training
            if scoring_shape is None or scoring_shape == shape
            else _StepSlots.allocate(scoring_shape, device)
        )
        self._stream = torch.cuda.Stream(device) if device.type == "cuda" else None

    @property
    def device_set(self) -> StepInput:
        """The StepInput the step program trains on (the host slot on a
        CPU).

        Inputs: none. Output: StepInput. Side effects: none.
        Exceptions: none.

        Example:
            >>> program.run(feeder.device_set)
        """
        return self._training.device_set

    @property
    def scoring_set(self) -> StepInput:
        """The StepInput the step program scores (device_set itself when
        the scoring shape is the training one).

        Inputs: none. Output: StepInput. Side effects: none.
        Exceptions: none.

        Example:
            >>> program.score(feeder.scoring_set, generator)
        """
        return self._scoring.device_set

    def on_window(self, window: FeedWindow) -> None:
        """Every feed (once, however many dojos it draws) of a dojo in
        window starts its cursor over the views.

        Inputs: window (the views of the dojos it trains). Output: none.
        Side effects: the feeds' cursors. Exceptions: as the feeds'.

        Example:
            >>> feeder.on_window(FeedWindow(3, views))
        """
        started: set[int] = set()
        for dojo, feed in self._feeds.items():
            if dojo in window.views and id(feed) not in started:
                started.add(id(feed))
                feed.on_window(window)

    def train_step(
        self,
        compose: Callable[[StepBuilder], int],
        learning_rates: tuple[float, float],
    ) -> StepManifest | None:
        """One TRAIN step: compose fills a fresh builder (a StepComposer's
        compose over the step's order and seeds), then the step is
        finished, every feed moved past its draws, and the step on its
        way to the device set (the compute stream waits for the copy).

        Inputs: compose (builder -> examples and lessons added),
            learning_rates (encoder, heads).
        Output: the step's StepManifest, or None when compose added
            nothing (the step is not finished and nothing is copied).
        Side effects: writes the host slot (after the previous copy is
            done); moves the feeds that drew; queues the copy.
        Exceptions: as compose, the feeds and the builder (the feeds then
            stay where they were).

        Example:
            >>> manifest = feeder.train_step(lambda b: composer.compose(order, b, seeds), rates)
        """
        manifest = self._built(self._training, Split.TRAIN, compose, learning_rates)

        # Every feed moves past its draws (0 for one that drew nothing)
        if manifest is not None:
            for feed in self._distinct_feeds():
                feed.advance(manifest)
        return manifest

    def _distinct_feeds(self) -> list[ExampleFeed]:
        """Each feed once (a feed may serve several dojos), in dojo order.

        Private helper - single consumer is train_step.
        Inputs: none. Output: list. Side effects: none. Exceptions: none.
        """
        result: list[ExampleFeed] = []
        seen: set[int] = set()
        for feed in self._feeds.values():
            if id(feed) not in seen:
                seen.add(id(feed))
                result.append(feed)
        return result

    def scoring_step(
        self, split: Split, draw: Callable[[StepBuilder], int]
    ) -> StepManifest | None:
        """One scoring step of split: draw fills a fresh builder (a feed's
        draw_scored over a scoring pass's cursor), then the step is
        finished and on its way to the scoring set, as train_step's.

        Inputs: split (not TRAIN), draw (builder -> examples kept).
        Output: the step's StepManifest, or None when draw kept nothing
            (nothing is copied).
        Side effects: as train_step, without moving any feed: the scoring
            slot and set are rewritten (the training ones when the shapes
            are equal), so no train_step may wait for its run.
        Exceptions: ValueError for TRAIN; KeyError for a split without
            visible cards; as draw and the builder.

        Example:
            >>> scoring_step(Split.VALIDATION, lambda b: feed.draw_scored(b, cursor, seeds))
        """
        if split is Split.TRAIN:
            raise ValueError("scoring steps are of VALIDATION or TEST")
        return self._built(self._scoring, split, draw, _NO_LEARNING)

    def write_empty_steps(self) -> None:
        """An empty step (every card padding, every lesson block padding)
        into each device set, training and scoring: full shapes with
        nothing to learn, what the VRAM probe runs (a real step
        overwrites the sets).

        Inputs: none. Output: none.
        Side effects: writes the host slots (after their last copies are
            done); queues the copies. Exceptions: none.

        Example:
            >>> feeder.write_empty_steps()
        """
        for slots in {id(s): s for s in (self._training, self._scoring)}.values():
            if slots.copied is not None:
                slots.copied.synchronize()
                slots.copied = None
            builder = StepBuilder(self._planner, slots.slot, self._visible[Split.TRAIN])
            builder.finish(_NO_LEARNING)
            self._copy(slots)

    def _built(
        self,
        slots: _StepSlots,
        split: Split,
        draw: Callable[[StepBuilder], int],
        learning_rates: tuple[float, float],
    ) -> StepManifest | None:
        """A step of split into slots: once the slot's last copy is done,
        a builder over it, draw, finish, the copy; None when draw kept
        nothing.

        Private helper - consumers are train_step and scoring_step.
        Inputs: slots, split, draw, learning_rates.
        Output: StepManifest or None.
        Side effects: writes the slot; queues the copy.
        Exceptions: KeyError for a split without visible cards; as draw
            and the builder.
        """
        visible = self._visible[split]

        # The slot is free once its last copy is done
        if slots.copied is not None:
            slots.copied.synchronize()
            slots.copied = None

        # Build, finish and copy the step
        builder = StepBuilder(self._planner, slots.slot, visible)
        if draw(builder) == 0:
            return None
        result = builder.finish(learning_rates)
        self._copy(slots)
        return result

    def _copy(self, slots: _StepSlots) -> None:
        """slots' host slot to its device set on the copy stream, after the
        compute stream's queued work (the previous step reads the set), the
        compute stream waiting for it (nothing on a CPU).

        Private helper - consumers are _built and write_empty_steps.
        Inputs: slots. Output: none. Side effects: queues copies; records
            the copy's event in slots. Exceptions: none.
        """
        if self._stream is None:
            return
        compute = torch.cuda.current_stream(self._stream.device)
        self._stream.wait_stream(compute)
        copied = slots.slot.copy_to(slots.device_set, self._stream)
        compute.wait_event(copied)
        slots.copied = copied

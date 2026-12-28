"""StepFeeder: the step program's planning side, inline on the training
thread (plans/step_program.md, build step 4b).

It holds the run's example feeds (one per dojo), its StepPlanner, one
host StepInput (pinned on a GPU) that steps are built into, and the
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
"""

from typing import Callable, Mapping

import numpy as np
import torch

from src.dojos.resident.example_feed import EVERY_EXAMPLE, ExampleFeed, FeedWindow
from src.schema.splits import Split
from src.utils.step_planning.step_builder import StepBuilder, StepManifest
from src.utils.step_planning.step_input import StepInput, StepShape
from src.utils.step_planning.step_planner import StepPlanner
from src.utils.step_planning.visible_cards import VisibleCards

# A scoring step's learning rates: it trains nothing
_NO_LEARNING = (0.0, 0.0)


class StepFeeder:
    """Builds steps from the run's feeds into one host slot and copies
    each to the step program's device set."""

    def __init__(
        self,
        planner: StepPlanner,
        feeds: Mapping[str, ExampleFeed],
        shape: StepShape,
        visible: Mapping[Split, VisibleCards],
        device: torch.device,
    ) -> None:
        """Inputs: planner (the run's), feeds (dojo name -> the feed that
            draws it), shape (every step's), visible (each split's
            VisibleCards; TRAIN at least), device (the model's).
        Output: none. Side effects: allocates the host slot (pinned on a
            GPU) and, on a GPU, the device set and a copy stream.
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
        on_gpu = device.type == "cuda"
        self._planner = planner
        self._feeds = dict(feeds)
        self._visible = visible
        self._slot = StepInput.allocate(shape, torch.device("cpu"), pinned=on_gpu)
        self._device_set = (
            StepInput.allocate(shape, device, pinned=False) if on_gpu else self._slot
        )
        self._stream = torch.cuda.Stream(device) if on_gpu else None
        self._copied: torch.cuda.Event | None = None

    @property
    def device_set(self) -> StepInput:
        """The StepInput the step program reads (the host slot on a CPU).

        Inputs: none. Output: StepInput. Side effects: none.
        Exceptions: none.

        Example:
            >>> program.run(feeder.device_set)
        """
        return self._device_set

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
        dojo: str,
        seeds: np.random.SeedSequence,
        learning_rates: tuple[float, float],
    ) -> StepManifest | None:
        """One TRAIN step of dojo's next examples, built and on its way to
        the device set (the compute stream waits for the copy).

        Inputs: dojo (a fed dojo of the window), seeds (the step's),
            learning_rates (encoder, heads).
        Output: the step's StepManifest, or None when the dojo drew
            nothing (the step is not finished and nothing is copied).
        Side effects: writes the host slot (after the previous copy is
            done); moves dojo's feed; queues the copy.
        Exceptions: KeyError for a dojo without a feed; as the feed and
            the builder (the feed then stays where it was).

        Example:
            >>> manifest = feeder.train_step("rarity.mtg", seeds, (3e-4, 3e-3))
        """
        feed = self._feeds[dojo]

        # The dojo's draw, finished and copied; the feed moved past it
        manifest = self._built(
            Split.TRAIN,
            lambda builder: feed.draw(dojo, builder, EVERY_EXAMPLE, seeds),
            learning_rates,
        )
        if manifest is not None:
            feed.advance(manifest)
        return manifest

    def scoring_step(
        self, split: Split, draw: Callable[[StepBuilder], int]
    ) -> StepManifest | None:
        """One scoring step of split: draw fills a fresh builder (a feed's
        draw_scored over a scoring pass's cursor), then the step is
        finished and on its way to the device set, as train_step's.

        Inputs: split (not TRAIN), draw (builder -> examples kept).
        Output: the step's StepManifest, or None when draw kept nothing
            (nothing is copied).
        Side effects: as train_step, without moving any feed: the slot
            and the device set are rewritten, so no train_step may wait
            for its run.
        Exceptions: ValueError for TRAIN; KeyError for a split without
            visible cards; as draw and the builder.

        Example:
            >>> scoring_step(Split.VALIDATION, lambda b: feed.draw_scored(b, cursor, seeds))
        """
        if split is Split.TRAIN:
            raise ValueError("scoring steps are of VALIDATION or TEST")
        return self._built(split, draw, _NO_LEARNING)

    def _built(
        self,
        split: Split,
        draw: Callable[[StepBuilder], int],
        learning_rates: tuple[float, float],
    ) -> StepManifest | None:
        """A step of split: once the slot's last copy is done, a builder
        over it, draw, finish, the copy; None when draw kept nothing.

        Private helper - consumers are train_step and scoring_step.
        Inputs: split, draw, learning_rates. Output: StepManifest or None.
        Side effects: writes the slot; queues the copy.
        Exceptions: KeyError for a split without visible cards; as draw
            and the builder.
        """
        visible = self._visible[split]

        # The slot is free once its last copy is done
        if self._copied is not None:
            self._copied.synchronize()
            self._copied = None

        # Build, finish and copy the step
        builder = StepBuilder(self._planner, self._slot, visible)
        if draw(builder) == 0:
            return None
        result = builder.finish(learning_rates)
        self._copy()
        return result

    def _copy(self) -> None:
        """The host slot to the device set on the copy stream, after the
        compute stream's queued work (the previous step reads the set), the
        compute stream waiting for it (nothing on a CPU).

        Private helper - single consumer is _built.
        Inputs: none. Output: none. Side effects: queues copies; records
            the copy's event. Exceptions: none.
        """
        if self._stream is None:
            return
        compute = torch.cuda.current_stream(self._stream.device)
        self._stream.wait_stream(compute)
        copied = self._slot.copy_to(self._device_set, self._stream)
        compute.wait_event(copied)
        self._copied = copied

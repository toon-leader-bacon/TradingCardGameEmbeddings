"""DeviceStep: one bay's arrays on the device, the part the device stage
reads (plans/step_planner.md, "From a ready plan to the device"), in
the packed slot layout (StepBuffers).

A DeviceStep is allocated once and copied into every step (copy_from),
never allocated per step: the training thread keeps the step copies'
sets (step_copies.py), scoring one, and canonical reading one per
call. Only the arrays PlannedAssembler reads are held:
chunk ids, weights, card offsets, the vector mod masks, group ids and
copies. The
segment arrays, rows and absent stay on the host (nothing on the device
reads them yet).

Group ids are copied as the bay holds them (-1 for padding rows); the
assembler gives padding rows their own groups on the device.
"""

import math
from dataclasses import dataclass

import torch

from src.utils.step_planning.step_buffers import StepBuffers
from src.utils.step_planning.step_limits import StepLimits


@dataclass(frozen=True, eq=False)
class DeviceStep:
    """A bay's device arrays, shaped as StepBuffers' fields of the same
    names: chunk_ids int32 [P_max], weights float32 [P_max],
    card_offsets int32 [B_max + 1], vector_selections bool [V, P_max],
    group_ids int32 [B_max] (-1 for padding), copies float32 [B_max]."""

    limits: StepLimits
    vector_mods: int
    chunk_ids: torch.Tensor
    weights: torch.Tensor
    card_offsets: torch.Tensor
    vector_selections: torch.Tensor
    group_ids: torch.Tensor
    copies: torch.Tensor

    @classmethod
    def allocate(
        cls, limits: StepLimits, vector_mods: int, device: torch.device
    ) -> "DeviceStep":
        """Every array, allocated once on device (contents undefined until
        copy_from).

        Inputs: limits, vector_mods (V >= 0), device.
        Output: DeviceStep. Side effects: allocates device memory.
        Exceptions: ValueError for vector_mods < 0.

        Example:
            >>> step = DeviceStep.allocate(parts.limits, parts.vector_mods, device)
        """
        if vector_mods < 0:
            raise ValueError(f"vector_mods must be >= 0, got {vector_mods}")
        arrays = {
            name: torch.empty(shape, dtype=dtype, device=device)
            for name, shape, dtype in _fields_of(limits, vector_mods)
        }
        return cls(limits=limits, vector_mods=vector_mods, **arrays)

    @classmethod
    def copied_from(cls, bay: StepBuffers, device: torch.device) -> "DeviceStep":
        """bay's arrays on device in a DeviceStep of their own, copied
        synchronously (a one-off read: tests and tools).

        Inputs: bay, device. Output: DeviceStep sharing no storage with bay.
        Side effects: allocates; synchronous host-to-device copies.
        Exceptions: none.

        Example:
            >>> assembler.assembled(DeviceStep.copied_from(bay, device), generator)
        """
        result = cls.allocate(bay.limits, bay.vector_mods, device)
        result.copy_from(bay, non_blocking=False)
        return result

    @staticmethod
    def byte_count(limits: StepLimits, vector_mods: int) -> int:
        """The device bytes one DeviceStep holds, from shapes (what a run
        declares as fixed bytes per set).

        Inputs: limits, vector_mods (V >= 0). Output: int.
        Side effects: none. Exceptions: none.

        Example:
            >>> DeviceStep.byte_count(StepLimits.padded(1024, 64), 2)
            667652
        """
        return sum(
            math.prod(shape) * dtype.itemsize
            for _, shape, dtype in _fields_of(limits, vector_mods)
        )

    @staticmethod
    def copied_arrays_of(bay: StepBuffers) -> tuple[torch.Tensor, ...]:
        """bay's arrays a DeviceStep copies, in copy order (the one list:
        what must be pinned for a non-blocking copy).

        Inputs: bay. Output: tuple of its CPU tensors. Side effects: none.
        Exceptions: none.

        Example:
            >>> all(a.is_pinned() for a in DeviceStep.copied_arrays_of(bay))
        """
        return tuple(getattr(bay, name) for name in _FIELD_NAMES)

    def copy_from(self, bay: StepBuffers, non_blocking: bool) -> None:
        """Overwrite every array with bay's, on the current stream.

        Inputs: bay (this step's limits and vector mod count), non_blocking
            (True only from a pinned bay; the caller keeps the bay unwritten
            until the copy completes).
        Output: none. Side effects: host-to-device copies (blocking unless
            non_blocking).
        Exceptions: ValueError if bay holds other limits or another vector
            mod count.

        Example:
            >>> sets[0].copy_from(bay, non_blocking=True)
        """
        # Validate inputs
        self._require_shaped_as(bay)

        # Field by field, each into its preallocated array
        for target, source in self._pairs_with(bay):
            target.copy_(source, non_blocking=non_blocking)

    def _require_shaped_as(self, bay: StepBuffers) -> None:
        """Refuse a bay of other limits or vector mod count, or a field of
        another shape or dtype (a copy would cast it silently).

        Private helper - single consumer is copy_from. Inputs: bay.
        Output: none. Side effects: none. Exceptions: ValueError.
        """
        if bay.limits != self.limits or bay.vector_mods != self.vector_mods:
            raise ValueError(
                f"a bay of {bay.limits} with {bay.vector_mods} vector mod entries "
                f"into a device step of {self.limits} with {self.vector_mods}"
            )
        for name, (target, source) in zip(_FIELD_NAMES, self._pairs_with(bay)):
            if target.shape != source.shape or target.dtype != source.dtype:
                raise ValueError(
                    f"the bay's {name} is {source.dtype} {tuple(source.shape)}, "
                    f"the device step's {target.dtype} {tuple(target.shape)}"
                )

    def _pairs_with(
        self, bay: StepBuffers
    ) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
        """(device array, bay array) for every field this step holds.

        Private helper - single consumer is copy_from. Inputs: bay.
        Output: tuple of pairs. Side effects: none. Exceptions: none.
        """
        return tuple(
            (getattr(self, name), source)
            for name, source in zip(_FIELD_NAMES, self.copied_arrays_of(bay))
        )


# The bay fields a DeviceStep holds, in copy order
_FIELD_NAMES = (
    "chunk_ids",
    "weights",
    "card_offsets",
    "vector_selections",
    "group_ids",
    "copies",
)


def _fields_of(
    limits: StepLimits, vector_mods: int
) -> tuple[tuple[str, tuple[int, ...], torch.dtype], ...]:
    """Each held field's (name, shape, dtype), as StepBuffers allocates it.

    Private helper - consumers are DeviceStep.allocate and byte_count.
    Inputs: limits, vector_mods. Output: tuple in _FIELD_NAMES order.
    Side effects: none. Exceptions: none.
    """
    cards, slots = limits.max_cards, limits.max_slots
    return (
        ("chunk_ids", (slots,), torch.int32),
        ("weights", (slots,), torch.float32),
        ("card_offsets", (cards + 1,), torch.int32),
        ("vector_selections", (vector_mods, slots), torch.bool),
        ("group_ids", (cards,), torch.int32),
        ("copies", (cards,), torch.float32),
    )

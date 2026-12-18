"""ChunkBatch: a batch of cards as weighted sets of chunk vectors, the
chunked model's whole input.

Card i's chunk j is vectors[i, j], with weight weights[i, j] in [0, 1]
(0: absent or dropped; 1: full; between: dimmed) and key key_ids[i, j]
(a KeyRegistry id; NO_KEY for a whole-card chunk or padding). The chunk
axis is a set: no reader may depend on its order.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True, eq=False)
class ChunkBatch:
    """B cards, C chunk slots each, width d.

    vectors: float32 [B, C, d].
    weights: float32 [B, C], each in [0, 1] (not checked: that would read
        the device).
    key_ids: int32 [B, C], KeyRegistry ids.
    """

    vectors: torch.Tensor
    weights: torch.Tensor
    key_ids: torch.Tensor

    def __post_init__(self) -> None:
        """Refuse parts whose shapes, dtypes or devices disagree (checked
        once per batch, from metadata only: no device read).

        Inputs: none. Output: none. Side effects: none.
        Exceptions: ValueError naming the first disagreement.
        """
        vectors, weights, key_ids = self.vectors, self.weights, self.key_ids
        problems: list[str] = []
        if vectors.dim() != 3 or vectors.dtype != torch.float32:
            problems.append(f"vectors are {vectors.dtype} {tuple(vectors.shape)}")
        if weights.dtype != torch.float32 or weights.shape != vectors.shape[:2]:
            problems.append(f"weights are {weights.dtype} {tuple(weights.shape)}")
        if key_ids.dtype != torch.int32 or key_ids.shape != vectors.shape[:2]:
            problems.append(f"key_ids are {key_ids.dtype} {tuple(key_ids.shape)}")
        if not (vectors.device == weights.device == key_ids.device):
            problems.append(
                f"parts are on {vectors.device}, {weights.device}, {key_ids.device}"
            )
        if problems:
            raise ValueError(
                "a ChunkBatch needs float32 vectors [B, C, d], float32 weights and "
                f"int32 key_ids [B, C], on one device: {'; '.join(problems)}"
            )

    @property
    def card_count(self) -> int:
        """B. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return int(self.vectors.shape[0])

    @property
    def width(self) -> int:
        """d. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return int(self.vectors.shape[2])

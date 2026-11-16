"""CardInputs: one game's X, every text a run trains on, encoded before
step 1.

X is [n, V, d]: a row per CardRows row (whatever its tier; visibility is
the positive structures' job), a slot per VariantSpec recipe, the frozen
pooled feature of that text. The text encoder never runs inside the
training loop, so a run can never draw a text it has not encoded. The
sentinel row is zeros and is never sampled.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch

from src.data_refinement.card_binder.card_lookup import CardLookup
from src.dojos.augmentation_defaults import deck_defining_fields
from src.encoder_model.card_encoder_model import CardEncoderModel
from src.encoder_model.precision import Precision, parameter_device
from src.schema.card import GenericCard
from src.training.resident_training.card_rows import CardRows
from src.training.resident_training.variants.variant_factory import (
    VariantFactory,
    VariantSpec,
    VariantTally,
)

# X's storage dtype, whatever the run's compute precision
FEATURE_DTYPE = torch.float16

# Cards encoded per pooled_features call: bounds the transient full-width
# copy to one block (4096 cards x V x d), whatever n is
_ENCODE_BLOCK_CARDS = 4096


@dataclass(frozen=True, eq=False)
class CardInputs:
    """One game's X and its slot draw weights; shared by every source of
    the game.

    rows: the row space X was built against.
    variant_spec: the recipes behind the slots (slot 0 is the TEST slot).
    features: [n, V, d] FEATURE_DTYPE, on the model's device; zeros at
        rows.unknown_row.
    variant_weights: float32 [V], variant_spec.weights(), on the same
        device: each slot's TRAIN draw probability.
    tally: the game's VariantTally (printed under --check).
    """

    rows: CardRows
    variant_spec: VariantSpec
    features: torch.Tensor
    variant_weights: torch.Tensor
    tally: VariantTally

    def __post_init__(self) -> None:
        """Refuse an X that does not match its parts (rule 2: checked once,
        here, never per step). Reads variant_weights back to the host once.

        Inputs: none. Output: none. Side effects: one device read.
        Exceptions: ValueError if features is not [rows.count,
            variant_spec.count, d] FEATURE_DTYPE; variant_weights is not
            float32 [V] on features' device, close to variant_spec.weights();
            or tally.slot_count or tally.canonical_slot disagrees with
            variant_spec, or tally.cards is not the rows' card count.
        """
        rows, spec = self.rows, self.variant_spec
        features, weights = self.features, self.variant_weights
        # X: one row per card row, one slot per recipe, stored at FEATURE_DTYPE
        if (
            features.dim() != 3
            or features.shape[:2] != (rows.count, spec.count)
            or features.dtype != FEATURE_DTYPE
        ):
            raise ValueError(
                f"{rows.game.value} features are {features.dtype} {tuple(features.shape)}, "
                f"want {FEATURE_DTYPE} ({rows.count}, {spec.count}, d)"
            )
        # The slot draw weights: the spec's, beside X
        expected = torch.tensor(spec.weights(), dtype=torch.float32)
        if (
            weights.dtype != torch.float32
            or weights.device != features.device
            or weights.shape != expected.shape
            or not torch.allclose(weights.cpu(), expected)
        ):
            raise ValueError(
                f"{rows.game.value} variant_weights must be float32 {spec.weights()} on "
                f"{features.device}"
            )
        # The tally was made under this spec, over this game's cards
        if (
            self.tally.slot_count != spec.count
            or self.tally.canonical_slot != spec.canonical_slot
            or self.tally.cards != rows.count - 1
        ):
            raise ValueError(
                f"{rows.game.value} tally counts {self.tally.cards} cards in "
                f"{self.tally.slot_count} slots (canonical "
                f"{self.tally.canonical_slot}), but the rows hold "
                f"{rows.count - 1} cards and the spec {spec.count} slots "
                f"(canonical {spec.canonical_slot})"
            )

    def slots_mostly_canonical(self) -> tuple[int, ...]:
        """The slots the script warns about: tally.slots_mostly_canonical().

        Inputs: none. Output: slot indexes, ascending.
        Side effects: none. Exceptions: none.

        Example:
            >>> inputs.slots_mostly_canonical()
            ()
        """
        return self.tally.slots_mostly_canonical()


def build_card_inputs(
    rows: CardRows,
    lookup: CardLookup,
    spec: VariantSpec,
    model: CardEncoderModel,
    precision: Precision,
) -> CardInputs:
    """Make every card's V texts and encode them all once, into X.

    The VariantFactory is built here, from spec and the game's own
    deck_defining_fields, so its tally is this game's alone and its deck
    fields cannot be another game's.

    Inputs: rows (the game's), lookup (holds the game's cards; every
        non-sentinel row's uuid must be in it), spec (the run's `inputs:`),
        model (on the run's device; its card_pipeline encodes, through its
        own feature cache when it has one), precision (the run's).
    Output: CardInputs on the model's device.
    Side effects: runs the frozen stages on texts the cache lacks (about
        n x V on a recipe set's first build); the cache's disk tier keeps
        them. Leaves the model in the train/eval mode it had. Peak extra
        device memory is X plus one block's pooled vectors.
    Exceptions: ValueError if a row's card is missing from lookup, the
        game has no cards (an all-zero X would train nothing), or
        precision is not the cache's.

    Example:
        >>> inputs = build_card_inputs(rows, shelf.card_lookup([game]), spec, model, "fp16")
        >>> inputs.features.shape
        torch.Size([28411, 4, 768])
    """
    pipeline = model.card_pipeline
    factory = VariantFactory(spec, deck_defining_fields(rows.game))

    # X, allocated once (zeros: the sentinel row stays zero)
    result_features = torch.zeros(
        (rows.count, spec.count, pipeline.pooling.output_dim),
        dtype=FEATURE_DTYPE,
        device=parameter_device(model),
    )

    # Fetch every card in row order (sentinel excluded), refusing a gap
    row_indexes, cards = _cards_in_row_order(rows, lookup)

    # Encode block by block in eval mode, writing each block into X;
    # texts are card-major: card c's slot i is texts[c * V + i]
    with _eval_mode(model):
        for start in range(0, len(cards), _ENCODE_BLOCK_CARDS):
            block = cards[start : start + _ENCODE_BLOCK_CARDS]
            texts = [text for card in block for text in factory.texts_of(card)]
            pooled = pipeline.pooled_features(texts, precision)
            block_rows = row_indexes[start : start + len(block)]
            result_features[block_rows] = pooled.view(len(block), spec.count, -1).to(
                FEATURE_DTYPE
            )

    variant_weights = torch.tensor(
        spec.weights(), dtype=torch.float32, device=result_features.device
    )
    return CardInputs(rows, spec, result_features, variant_weights, factory.tally())


def _cards_in_row_order(
    rows: CardRows, lookup: CardLookup
) -> tuple[torch.Tensor, list[GenericCard]]:
    """Private helper - single consumer is build_card_inputs.

    Inputs: rows, lookup.
    Output: (int64 [n - 1] CPU tensor of the rows, in order, without
        rows.unknown_row; the card of each of those rows, same order).
    Side effects: none.
    Exceptions: ValueError if rows holds no card but the sentinel, or
        naming the first row whose uuid lookup lacks
        (the snapshot and binder disagree, which the snapshot's stamp
        check should already have refused).
    """
    cards: list[GenericCard] = []
    row_indexes: list[int] = []
    for row, uuid in enumerate(rows.card_uuids):
        if row == rows.unknown_row:
            continue
        card = lookup.get_by_uuid(uuid)
        if card is None:
            raise ValueError(
                f"{rows.game.value} row {row} is card {uuid}, which the card lookup "
                "lacks; rebuild the card snapshot"
            )
        cards.append(card)
        row_indexes.append(row)
    if not cards:
        raise ValueError(f"{rows.game.value} has no cards besides the sentinel")
    return torch.tensor(row_indexes, dtype=torch.int64), cards


@contextmanager
def _eval_mode(model: CardEncoderModel) -> Iterator[None]:
    """Private helper - single consumer is build_card_inputs. The model in
    eval mode for the body, then back in the mode it had.

    Inputs: model. Output: a context manager.
    Side effects: sets and restores model's train/eval mode.
    Exceptions: whatever the body raises.
    """
    was_training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(was_training)

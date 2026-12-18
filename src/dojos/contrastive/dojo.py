"""ContrastiveDojo: the one dojo every contrastive style runs in.

See src/dojos/README.md's contrastive section. Implements the shared
`Dojo` contract (src/dojos/dojo.py): a "batch" is
one ContrastiveBatch built from a sample of decks, an "example" is one
source deck, and the batch budget is translated into a deck count (a
contrastive batch only makes sense whole - its negatives are the other
decks' items - so it is never split by card cost). It has no decoder
head: the loss reads the encoder's embeddings directly. Its only head is
the loss's own modules (a learnable temperature), when it has any.
"""

import dataclasses
import logging
from typing import Iterable, Iterator, Mapping, Sequence, cast

import torch
from torch import nn

from src.data_refinement.card_binder.card_lookup import CardLookup
from src.data_refinement.card_binder.visible_card_lookup import VisibleCardLookup
from src.dojos.contrastive.contrastive_batch import ContrastiveBatch
from src.dojos.contrastive.contrastive_loss import (
    ContrastiveLoss,
    ContrastiveLossModule,
    DegenerateBatchError,
)
from src.dojos.contrastive.styles.single_card import SingleCardInfoNCELoss
from src.dojos.contrastive.pair_constructor import ContrastivePairConstructor
from src.dojos.dojo import BatchBudget, DojoBatch
from src.dojos.file_managers.deck_source import DeckSource
from src.dojos.mods.mod import ModTally
from src.dojos.mods.mod_pipeline import ModPipeline
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.schema.padded_embeddings import ModelEmbeddings, PaddedEmbeddings
from src.schema.type_hints import BatchedTrainingInput, iter_cards

_logger = logging.getLogger(__name__)

# InfoNCE needs at least one other deck's items to act as negatives.
_MIN_DECKS_PER_SAMPLE = 2


class ContrastiveDojo:
    """Wires a DeckSource, a ContrastivePairConstructor, and a
    CardLookup into the `Dojo` contract. Owns its ContrastiveLoss
    internally (an injected collaborator with a sensible default) - same
    convention as every generic dojo cell."""

    def __init__(
        self,
        dealer: DeckSource,
        pair_constructor: ContrastivePairConstructor,
        card_lookup: CardLookup,
        holdout: HoldoutSpec,
        contrastive_loss: ContrastiveLoss | None = None,
        name: str = "contrastive",
        strict_version_check: bool = True,
        mod_pipeline: ModPipeline | None = None,
        loss_modules: Sequence[ContrastiveLossModule] = (),
    ) -> None:
        """
        Inputs:
            dealer: source of raw deck samples for every split.
            pair_constructor: turns one deck sample into one
                ContrastiveBatch - the swappable research surface (see
                pair_constructor.py). Its item shape must match
                contrastive_loss's expected item_embeddings shape - a
                dojo wiring invariant contrastive_loss.calculate()
                enforces at call time, not this constructor.
            card_lookup: the full card store; each split's batches are
                built through a VisibleCardLookup of it.
            holdout: which cards each split may see (must equal the
                training plan's spec), and which split each deck is in
                (must be the spec dealer was built from).
            contrastive_loss: the batch-level loss compute_loss
                delegates to. Defaults to SingleCardInfoNCELoss().
            name: this dojo's name in a training plan.
            mod_pipeline: augmentations applied to every item card after
                the pair constructor builds a batch (identities and
                positive cliques unchanged: a modded card is still the
                same card). Train-only mods run on TRAIN only. None means
                no mods.
            loss_modules: the modules contrastive_loss was built with
                (e.g. its ContrastiveTemperature); together they are this
                dojo's head: their trainable parameters are its
                trainable_parameters, and move_head_to and reset_head act
                on them. Empty (default) for a loss with nothing to learn.
            strict_version_check: when True (default), dealer's
                recorded CardBinder version (dealer.card_binder_version)
                is checked against
                card_lookup.version_for(dealer.source_game) before
                anything else; a mismatch (or a None recorded version)
                raises. False is the explicit escape hatch - it skips
                the check and logs a warning instead.
        Output: none (constructor).
        Side effects: none of its own beyond the check below (one
            logging.warning() when strict_version_check is False).
        Exceptions: ValueError if dealer's deck split is not holdout's
            (UnknownDeckSplitError, a ValueError, if holdout has none),
            or if strict_version_check is True and dealer's recorded
            CardBinder version is missing or doesn't match card_lookup's
            current one.
        """
        self.name = name
        self.holdout = holdout
        self._dealer = dealer
        self._pair_constructor = pair_constructor
        self._contrastive_loss = contrastive_loss or SingleCardInfoNCELoss()
        self._mod_pipeline = mod_pipeline or ModPipeline([])
        self._loss_modules = tuple(loss_modules)
        self._require_dealer_split_matches(dealer, holdout)
        self._check_deck_box_version(dealer, card_lookup, strict_version_check)
        self._lookups = {
            split: VisibleCardLookup(card_lookup, holdout, split) for split in Split
        }

    def batches(
        self, split: Split, budget: BatchBudget, max_examples: int | None = None
    ) -> Iterator[ContrastiveBatch]:
        """Yield one split's ContrastiveBatches within `budget`.

        Inputs: split (Split), budget (BatchBudget), max_examples (int |
            None): use only the split's first max_examples decks (the
            Dojo.batches contract); the last batch is trimmed to fit.
        Output: iterator of ContrastiveBatch. The budget alone sets the
            decks per batch (as many as fit, see _decks_within); the
            split's last batch holds whatever decks are left, so a split
            smaller than one batch still yields one. A deck group under
            _MIN_DECKS_PER_SAMPLE (a lone trailing deck) can't form a
            batch and is dropped. A degenerate batch (no
            anchor with both a positive and a negative, so no defined
            loss or baseline: e.g. the pair constructor skipped every
            deck but one for having too few visible cards) is logged and
            skipped rather than yielded.
            Only the TRAIN split reshuffles its decks; VALIDATION/TEST
            deal in fixed order. Item sampling inside the pair
            constructor still advances its own RNG, so a capped pass is
            deterministic in which decks it uses, not in which items.
        Side effects: one logging.warning() per skipped degenerate batch.
        Exceptions: ValueError if the budget can't fit
            _MIN_DECKS_PER_SAMPLE decks, or a built batch's actual cost
            exceeds it; whatever the pair constructor raises.

        Example:
            >>> next(dojo.batches(Split.TRAIN, BatchBudget(64, lambda c: 1)))
        """
        decks_per_batch = self._decks_within(budget)
        remaining = max_examples
        for deck_sample in self._dealer.decks_for(
            split, decks_per_batch, shuffle=split == Split.TRAIN, keep_remainder=True
        ):
            # Trim to the first max_examples decks, then drop what can't
            # be a batch; either only happens at the end of the pass
            if remaining is not None:
                deck_sample = deck_sample[:remaining]
                remaining -= len(deck_sample)
            if len(deck_sample) < _MIN_DECKS_PER_SAMPLE:
                return
            batch = self._pair_constructor.build(deck_sample, self._lookups[split])
            baseline = self._usable_baseline(batch)
            if baseline is None:
                _logger.warning(
                    "Skipping a degenerate ContrastiveBatch (no anchor with "
                    "both a positive and a negative) built from %d deck(s)",
                    len(deck_sample),
                )
                continue
            # Carried, so the training step does not compute it again
            batch = dataclasses.replace(batch, baseline=baseline)
            # Mod first, so the budget check sees the batch actually yielded
            batch = self._modded(batch, is_training=split == Split.TRAIN)
            self._check_within(batch, budget)
            yield batch

    def example_count(self, split: Split) -> int:
        """Approximate example count: decks in the split (before skips)."""
        return self._dealer.deck_count(split)

    def compute_loss(
        self, item_embeddings: ModelEmbeddings, batch: DojoBatch
    ) -> torch.Tensor:
        """Compute batch's contrastive loss from its items' raw embeddings.

        Inputs:
            item_embeddings: the shared encoder's forward() output for
                batch.inputs: PaddedEmbeddings, one row per item, whose
                shape (single-card vs. multi-card item) must match this
                dojo's contrastive_loss.
            batch: the ContrastiveBatch item_embeddings was computed
                for - supplies identities/positive_cliques to the loss.
        Output: a scalar loss tensor.
        Side effects: none.
        Exceptions: TypeError if batch isn't a ContrastiveBatch, or
            item_embeddings isn't PaddedEmbeddings (a multi-group batch);
            whatever
            self._contrastive_loss.calculate() raises (e.g. ValueError on
            a length or shape mismatch against batch.inputs).

        Example:
            >>> embeddings = encoder.forward(batch.inputs)
            >>> loss = dojo.compute_loss(embeddings, batch)
        """
        if not isinstance(batch, ContrastiveBatch):
            raise TypeError(f"{self.name} needs a ContrastiveBatch")
        if not isinstance(item_embeddings, PaddedEmbeddings):
            raise TypeError(f"{self.name} needs PaddedEmbeddings")
        return self._contrastive_loss.calculate(
            item_embeddings=item_embeddings,
            identities=batch.identities,
            positive_cliques=batch.positive_cliques,
        )

    def baseline_loss(self, batch: DojoBatch) -> float:
        """See Dojo.baseline_loss: the InfoNCE loss of constant logits on
        this batch's own shape (items, cliques, duplicate identities).

        Per batch, not one constant: the item count per batch follows the
        trainer's budget and each deck's visible cards, and a batch's
        duplicate cards shrink its negatives, so no single number fits
        every batch.
        Inputs: batch, a ContrastiveBatch this dojo yielded.
        Output: float > 0: batch.baseline when batches() set it, otherwise
            computed from the batch's identities and cliques.
        Side effects: none.
        Exceptions: TypeError if batch isn't a ContrastiveBatch; ValueError
            from the loss if the batch has no anchor or no negative.

        Example:
            >>> dojo.baseline_loss(next(dojo.batches(Split.VALIDATION, budget)))
            1.609...
        """
        if not isinstance(batch, ContrastiveBatch):
            raise TypeError(f"{self.name} needs a ContrastiveBatch")
        if batch.baseline is not None:
            return batch.baseline
        return self._contrastive_loss.constant_logit_loss(
            identities=batch.identities,
            positive_cliques=batch.positive_cliques,
        )

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        """The loss modules' parameters that require a gradient (e.g. a
        learnable temperature); none for a fixed-temperature loss."""
        return [
            parameter
            for module in self._loss_modules
            for parameter in module.parameters()
            if parameter.requires_grad
        ]

    def move_head_to(self, device: torch.device) -> None:
        """Move the loss modules to device (a no-op without any)."""
        for module in self._loss_modules:
            module.to(device)

    def reset_head(self) -> None:
        """Reset every loss module to its as-built state."""
        for module in self._loss_modules:
            module.reset()

    def mod_tallies(self) -> Mapping[str, ModTally]:
        """See Dojo.mod_tallies: its mod pipeline's tallies."""
        return self._mod_pipeline.mod_tallies()

    def _modded(self, batch: ContrastiveBatch, is_training: bool) -> ContrastiveBatch:
        """batch with its item cards passed through the mod pipeline (each
        item as an (item, None) datum); identities and positive cliques
        are kept. batch itself when the pipeline has no mods to run.

        Inputs: batch, is_training (selects train-only mods).
        Output: ContrastiveBatch.
        Side effects: advances the mods' random state and tallies.
        Exceptions: none from card data (the mods are best effort).
        """
        if not self._mod_pipeline.mods:
            return batch
        data = self._mod_pipeline.apply(
            [(item, None) for item in batch.inputs], is_training=is_training
        )
        inputs = cast(BatchedTrainingInput, [item for item, _ in data])
        return dataclasses.replace(batch, inputs=inputs)

    def _usable_baseline(self, batch: ContrastiveBatch) -> float | None:
        """batch's baseline when it has an anchor with a positive and a
        negative, i.e. its loss and baseline are defined; None otherwise,
        e.g. when every deck but one was skipped, or (missing card) every
        deck misses the same card.

        Private helper - single caller is batches().
        Inputs: batch, as the pair constructor built it.
        Output: float > 0, or None.
        Side effects: none.
        Exceptions: whatever the loss raises for a malformed batch (a
            pair-constructor bug); DegenerateBatchError means None.
        """
        try:
            return self._contrastive_loss.constant_logit_loss(
                batch.identities, batch.positive_cliques
            )
        except DegenerateBatchError:
            return None

    def _decks_within(self, budget: BatchBudget) -> int:
        """Decks per batch: as many as fit budget, assuming unit card cost.
        The budget is the only batch-size setting.

        Sized by real cards, not padded slots, so batch composition (and
        the number of negatives) does not depend on padding. The padding
        overhead is bounded by the style's item layout: under 2x for
        missing card, 1x for every other style.

        Inputs: budget. Output: int >= _MIN_DECKS_PER_SAMPLE.
        Side effects: none.
        Exceptions: ValueError if fewer than _MIN_DECKS_PER_SAMPLE fit.
        """
        result = budget.max_cost // self._pair_constructor.cards_per_deck
        if result < _MIN_DECKS_PER_SAMPLE:
            raise ValueError(
                f"Budget {budget.max_cost} fits only {result} deck(s) of "
                f"{self._pair_constructor.cards_per_deck} cards; contrastive "
                f"batches need at least {_MIN_DECKS_PER_SAMPLE}"
            )
        return result

    def _check_within(self, batch: ContrastiveBatch, budget: BatchBudget) -> None:
        """Raise ValueError if the batch's true card cost exceeds budget."""
        cost = sum(budget.cost_of(card) for card in iter_cards(batch.inputs))
        if cost > budget.max_cost:
            raise ValueError(
                f"Contrastive batch costs {cost}, over budget {budget.max_cost}"
            )

    def _require_dealer_split_matches(
        self, dealer: DeckSource, holdout: HoldoutSpec
    ) -> None:
        """Raise unless dealer splits decks by holdout: the dojo hides cards
        by holdout and deals decks by the dealer's split, and the two must
        be one spec.

        Private helper - single caller is __init__.
        Inputs: dealer, holdout. Output: None. Side effects: none.
        Exceptions: ValueError on a mismatch; UnknownDeckSplitError if
            holdout has no deck split.
        """
        expected = holdout.deck_split_key(dealer.source_game)
        if dealer.deck_split_key != expected:
            raise ValueError(
                f"{self.name}: the dealer splits decks by {dealer.deck_split_key}, "
                f"but this dojo's holdout splits them by {expected}"
            )

    def _check_deck_box_version(
        self, dealer: DeckSource, card_lookup: CardLookup, strict_version_check: bool
    ) -> None:
        """Raise if dealer's recorded CardBinder version doesn't match
        card_lookup - see __init__'s own docstring for the exact
        contract.

        Private helper - single caller is __init__.
        """
        if not strict_version_check:
            _logger.warning(
                "%s: skipping deck box version check (strict_version_check=False)",
                self.name,
            )
            return

        recorded_version = dealer.card_binder_version
        actual_version = card_lookup.version_for(dealer.source_game)
        if recorded_version != actual_version:
            raise ValueError(
                f"{self.name}: dealer's deck box was minted from CardBinder "
                f"version {recorded_version!r}, but the current one for "
                f"{dealer.source_game} is {actual_version!r} - regenerate "
                "the deck box"
            )

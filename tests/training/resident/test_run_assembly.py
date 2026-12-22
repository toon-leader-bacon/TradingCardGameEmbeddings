"""Tests for run assembly's parts that need no data on disk: the fixed
bytes, the built-dojo checks, derived dojos' covered rows,
and DojoBuildContext.dojo_chains."""

import dataclasses
from pathlib import Path
from typing import Any

import pytest

from src.data_refinement.card_chunking.frontier_depth import (
    FIELD_DEPTH,
    ROOT_DEPTH,
    FrontierDepth,
)

from src.dojos.loss.regression_objective import RegressionLossKind
from src.dojos.resident.dojo_building import DojoBuildContext
from src.dojos.resident.dojo_chains import DojoChains
from src.dojos.resident.head_reset_policy import HeadResetPolicy, NeverReset
from src.dojos.resident.resident_dojo import ResidentDojo
from src.dojos.tensor_tables.deck_table import DeckTables
from src.dojos.tensor_tables.table_store import TableStore
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec
from src.schema.splits import Split
from src.training.dojo_recipes.card_shelf import CardShelf
from src.training.resident import run_assembly
from src.utils.chunk_mods.chunk_mod_building import ChunkModContext
from src.utils.chunk_mods.chunk_edits import MaskEdit, SelectedEditSpec
from src.utils.chunk_mods.chunk_selections import FixedKeysSpec, RateSelectionSpec
from src.utils.chunk_mods.chunk_slot_mods import BorrowSpec, ShuffleChunksSpec
from src.utils.chunk_mods.expand_fields import ExpandFieldsSpec, expansions_in
from src.dojos.resident.contrastive.contrastive_specs import (
    ContrastiveDojoSpec,
    DeckPositivesSpec,
)
from tests.dojos.resident.contrastive.contrastive_fakes import (
    build_context as contrastive_context,
)
from src.utils.chunk_mods.fixed_keys import FixedKeys
from src.utils.chunk_inputs.chunk_tables import ChunkTables
from src.utils.chunk_mods.shared_suites import SharedSuites
from src.utils.chunk_mods.staged_chain import (
    EMPTY_CHAIN,
    StagedChain,
    built_staged_chain,
)
from tests.encoder_model.chunked.chunk_fakes import CPU, frozen_encoder
from tests.training.resident.resident_fakes import (
    HOLDOUT,
    MTG_ROWS,
    FakeDojo,
    chunked_model,
    run_tables,
)
from tests.utils.chunk_inputs.chunk_input_fakes import fake_vector_mod, two_games

# The fake model's embedding width (metric heads read it)
EMBEDDING_DIM = 8
_MTG = frozenset({GameId.MTG})
_EXPAND = ExpandFieldsSpec(RateSelectionSpec(0.5))
_RARITY_MASK = SelectedEditSpec(
    FixedKeysSpec(FixedKeys.of({GameId.MTG: ["rarity"]})), MaskEdit()
)


def _with_suites(context: DojoBuildContext) -> DojoBuildContext:
    """context with an mtg game suite (shuffle) and an every-card suite
    (a same-game borrow)."""
    suites = SharedSuites(
        built_staged_chain((BorrowSpec(1, 1),), context.mod_context, "every"),
        {
            GameId.MTG: built_staged_chain(
                (ShuffleChunksSpec(),), context.mod_context, "mtg"
            )
        },
    )
    return dataclasses.replace(context, shared_suites=suites)


@dataclasses.dataclass(frozen=True)
class _ChainSpec:
    """What DojoBuildContext.dojo_chains reads of a dojo spec."""

    augmentation: str | None = None
    takes_shared_augmentations: bool = True
    games: frozenset[GameId] = _MTG
    name: str = "d"
    base_depth: FrontierDepth = FIELD_DEPTH


def _chains(context: DojoBuildContext, spec: _ChainSpec) -> DojoChains:
    """spec's chains over an empty task chain."""
    return context.dojo_chains(spec, EMPTY_CHAIN)  # type: ignore[arg-type]


def _masked_task(
    context: DojoBuildContext, keys: FixedKeys | None = None
) -> StagedChain:
    """A masked-field task chain over keys (default: MTG's rarity)."""
    keys = keys or FixedKeys.of({GameId.MTG: ["rarity"]})
    spec = SelectedEditSpec(FixedKeysSpec(keys), MaskEdit())
    return built_staged_chain((spec,), context.mod_context, "task")


def _mod_count(chain: StagedChain) -> int:
    """chain's mods over its three stages."""
    return len(chain.size_mods) + len(chain.pointer_mods) + len(chain.vector_mods)


def _context(tmp_path: Path) -> DojoBuildContext:
    files = two_games(tmp_path)
    tables = ChunkTables.build(
        {game: f.chunk_snapshot for game, f in files.items()}, frozen_encoder(), CPU
    )
    snapshots = {game: f.card_snapshot for game, f in files.items()}
    return DojoBuildContext(
        tables,
        snapshots,
        RegressionLossKind.MSE,
        HOLDOUT,
        ChunkModContext.of(tables, snapshots, HOLDOUT, None),
        {
            "shuffled": (ShuffleChunksSpec(),),
            "borrowing": (BorrowSpec(1, 2),),
            "unordered": (ShuffleChunksSpec(), BorrowSpec(1, 2)),
            "expanding": (_EXPAND,),
            "expanding_masked": (_EXPAND, _RARITY_MASK),
        },
        DeckTables(CardShelf(tmp_path / "splits"), snapshots, HOLDOUT, CPU),
        TableStore(tmp_path / "tables"),
        EMBEDDING_DIM,
    )


class _Spec:
    def __init__(
        self, dojo: FakeDojo, derived: bool = False, name: str | None = None
    ) -> None:
        self.name = name or dojo.name
        self.games = frozenset({GameId.MTG})
        self.derived = derived
        self.augmentation: str | None = None
        self.head_reset: HeadResetPolicy = NeverReset()
        self._dojo = dojo
        self.contexts: list[DojoBuildContext] = []

    def built(self, context: DojoBuildContext) -> ResidentDojo[Any, Any]:
        self.contexts.append(context)
        return self._dojo


class TestDojoChains:
    def test_no_augmentation_is_the_task_alone(self, tmp_path: Path) -> None:
        chains = _chains(_context(tmp_path), _ChainSpec())

        assert chains.chain_for(GameId.MTG, Split.TRAIN) == EMPTY_CHAIN

    def test_the_named_chain_runs_on_train_only(self, tmp_path: Path) -> None:
        chains = _chains(_context(tmp_path), _ChainSpec("borrowing"))

        train = chains.chain_for(GameId.MTG, Split.TRAIN)
        (borrow,) = train.size_mods
        assert borrow.max_added(GameId.MTG) == 2 and _mod_count(train) == 1
        assert chains.chain_for(GameId.MTG, Split.VALIDATION) == EMPTY_CHAIN

    def test_an_unknown_chain_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="'d'.*'missing'"):
            _chains(_context(tmp_path), _ChainSpec("missing"))

    def test_a_chain_out_of_stage_order_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="'d'.*'unordered'.*stage order"):
            _chains(_context(tmp_path), _ChainSpec("unordered"))

    @pytest.mark.parametrize("split", list(Split))
    def test_every_chain_is_at_the_dojos_base_depth(
        self, tmp_path: Path, split: Split
    ) -> None:
        chains = _chains(_context(tmp_path), _ChainSpec(base_depth=ROOT_DEPTH))

        assert chains.chain_for(GameId.MTG, split).base_depth == ROOT_DEPTH

    def test_vector_mods_run_at_root_depth(self, tmp_path: Path) -> None:
        context = _context(tmp_path)
        task = StagedChain(vector_mods=(fake_vector_mod("dim"),))

        chains = context.dojo_chains(
            _ChainSpec(base_depth=ROOT_DEPTH), task  # type: ignore[arg-type]
        )

        assert chains.chain_for(GameId.MTG, Split.TRAIN).base_depth == ROOT_DEPTH

    def test_chunk_mods_run_at_root_depth(self, tmp_path: Path) -> None:
        context = _context(tmp_path)
        task = built_staged_chain((ShuffleChunksSpec(),), context.mod_context, "task")
        spec = _ChainSpec("borrowing", base_depth=ROOT_DEPTH)

        chains = context.dojo_chains(spec, task)  # type: ignore[arg-type]

        assert _mod_count(chains.chain_for(GameId.MTG, Split.TRAIN)) == 2

    def test_a_masked_field_dojo_is_refused_at_root_depth(self, tmp_path: Path) -> None:
        context = _context(tmp_path)
        spec = _ChainSpec(base_depth=ROOT_DEPTH)

        with pytest.raises(
            ValueError, match="'d' masks fields \\(mtg\\).*base depth 0"
        ):
            context.dojo_chains(spec, _masked_task(context))  # type: ignore[arg-type]

    def test_a_random_task_mask_is_allowed_at_root_depth(self, tmp_path: Path) -> None:
        context = _context(tmp_path)
        task = built_staged_chain(
            (SelectedEditSpec(RateSelectionSpec(0.5), MaskEdit()),),
            context.mod_context,
            "random",
        )

        chains = context.dojo_chains(
            _ChainSpec(base_depth=ROOT_DEPTH), task  # type: ignore[arg-type]
        )

        assert chains.chain_for(GameId.MTG, Split.TRAIN).pointer_mods

    def test_the_shared_suites_join_a_dojo_that_takes_them(
        self, tmp_path: Path
    ) -> None:
        context = _with_suites(_context(tmp_path))

        taking = _chains(context, _ChainSpec())
        off = _chains(context, _ChainSpec(takes_shared_augmentations=False))

        assert _mod_count(taking.chain_for(GameId.MTG, Split.TRAIN)) == 2
        assert taking.chain_for(GameId.MTG, Split.TEST) == EMPTY_CHAIN
        assert off.chain_for(GameId.MTG, Split.TRAIN) == EMPTY_CHAIN

    def test_an_expansion_skips_the_tasks_masked_keys(self, tmp_path: Path) -> None:
        context = _context(tmp_path)
        keys = FixedKeys.of({GameId.MTG: ["rarity"]})

        task = _masked_task(context, keys)

        chains = context.dojo_chains(_ChainSpec("expanding"), task)  # type: ignore[arg-type]

        (expand,) = expansions_in(chains.chain_for(GameId.MTG, Split.TRAIN))
        rarity = context.tables.registry.id_of(GameId.MTG, "rarity")
        expected = context.tables.key_tree.subtree_mask({rarity})
        assert expand.skipped.tolist() == expected.tolist()

    def test_an_augmentations_certain_mask_closes_no_expansion(
        self, tmp_path: Path
    ) -> None:
        # Only the task is read: an augmentation's mask never skips keys
        context = _context(tmp_path)

        chains = _chains(context, _ChainSpec("expanding_masked"))

        (expand,) = expansions_in(chains.chain_for(GameId.MTG, Split.TRAIN))
        assert not expand.skipped.any()

    def test_an_augmentations_certain_mask_is_allowed_at_root_depth(
        self, tmp_path: Path
    ) -> None:
        context = _context(tmp_path)

        chains = _chains(context, _ChainSpec("expanding_masked", base_depth=ROOT_DEPTH))

        assert chains.chain_for(GameId.MTG, Split.TRAIN).pointer_mods

    def test_two_expansions_are_refused_naming_their_sources(
        self, tmp_path: Path
    ) -> None:
        context = _context(tmp_path)
        every = built_staged_chain((_EXPAND,), context.mod_context, "every")
        context = dataclasses.replace(context, shared_suites=SharedSuites(every, {}))

        with pytest.raises(
            ValueError, match="'d'.*augmentation 'expanding', the every-card suite"
        ):
            _chains(context, _ChainSpec("expanding"))

    def test_a_task_holding_an_expansion_is_refused(self, tmp_path: Path) -> None:
        context = _context(tmp_path)
        task = built_staged_chain((_EXPAND,), context.mod_context, "task")

        with pytest.raises(ValueError, match="'d'.*its task holds an expansion"):
            context.dojo_chains(_ChainSpec(), task)  # type: ignore[arg-type]

    def test_a_game_suite_runs_on_its_own_game_only(self, tmp_path: Path) -> None:
        context = _with_suites(_context(tmp_path))
        both = frozenset({GameId.MTG, GameId.GUNDAM})

        chains = _chains(context, _ChainSpec(games=both))

        # mtg: its game suite (shuffle) and the every-card suite (borrow)
        assert _mod_count(chains.chain_for(GameId.MTG, Split.TRAIN)) == 2
        assert _mod_count(chains.chain_for(GameId.GUNDAM, Split.TRAIN)) == 1


class TestBuiltDojos:
    def test_derived_dojos_see_the_others_rows(self, tmp_path: Path) -> None:
        context = _context(tmp_path)
        plain, derived = _Spec(FakeDojo("a", 4)), _Spec(FakeDojo("m", 4), derived=True)

        built = run_assembly._built_dojos((derived, plain), context)  # type: ignore[arg-type]

        assert list(built) == ["m", "a"]
        assert plain.contexts[0].covered_rows is None
        covered = derived.contexts[0].covered_rows
        assert covered is not None
        assert covered[GameId.MTG][Split.TRAIN].sum() == MTG_ROWS // 2
        assert not covered[GameId.MTG][Split.TEST].any()
        assert not covered[GameId.GUNDAM][Split.TRAIN].any()

    def test_a_dojo_not_named_as_its_spec_is_refused(self, tmp_path: Path) -> None:
        spec = _Spec(FakeDojo("a", 4), name="b")
        with pytest.raises(ValueError, match="built a dojo named"):
            run_assembly._built_dojos((spec,), _context(tmp_path))  # type: ignore[arg-type]

    def test_a_dojo_under_another_holdout_is_refused(self, tmp_path: Path) -> None:
        other = HoldoutSpec(9, (8, 1, 1), frozenset())
        spec = _Spec(FakeDojo("a", 4, holdout=other))
        with pytest.raises(ValueError, match="holdout"):
            run_assembly._built_dojos((spec,), _context(tmp_path))  # type: ignore[arg-type]


def test_a_planned_contrastive_dojo_may_expand_fields(tmp_path: Path) -> None:
    context = dataclasses.replace(
        contrastive_context(tmp_path),
        chains={"expanding": (_EXPAND,)},
    )
    spec = ContrastiveDojoSpec(
        name="decks.single_card",
        game=GameId.MTG,
        augmentation="expanding",
        head_reset=NeverReset(),
        positives=DeckPositivesSpec(),
    )

    built = run_assembly._built_dojos((spec,), context)

    chain = built[spec.name].chains().chain_for(GameId.MTG, Split.TRAIN)
    assert expansions_in(chain)


def test_fixed_bytes_count_x_the_model_its_training_state_and_the_reserve(
    tmp_path: Path,
) -> None:
    tables = run_tables(tmp_path)
    model = chunked_model(tables)
    encoder = frozen_encoder()

    fixed = run_assembly.fixed_bytes_of(tables, model, encoder, 1000)

    x_bytes = sum(
        t.numel() * t.element_size()
        for c in tables.games.values()
        for t in (
            c.table,
            c.chunk_key_ids,
            c.masked_chunk_ids,
        )
    )
    parameter_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    expected = 1000 + x_bytes + 4 * parameter_bytes + buffer_bytes + encoder.stage_bytes
    assert fixed == expected

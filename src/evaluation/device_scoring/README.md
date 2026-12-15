# evaluation/device_scoring

Scores one game's card embeddings on the device (GPU or CPU) from index
tensors: same-deck retrieval AUC in four views, leave-one-out nearest
label centroid, variance shares and effective rank, and mean cosine.
Nothing here knows cards, models or holdouts: rows are integers in a row
space a driver chose (a card snapshot's row order under one holdout), and
every input is a mask or an index tensor.

The resident trainer scores games through it every swept round
(`src/training/resident/round_scoring.py`, `game_scoring.py`: VALIDATION,
for checkpoint selection). The offline analyses in `intrinsic/` still
compute their own versions of deck AUC, label compactness and effective
rank; routing them through this package is a follow-up.

**Import rule.** This package imports only `torch`, `numpy`,
`src.schema` and `src.data_refinement.snapshots`; never `src.training` or
`src.dojos`. Training imports it, not the other way round.

## Files

- [scoring_sets.py](scoring_sets.py): what one game is scored on.
  `RowSpaceKey` (game, card snapshot stamp, holdout, row count; two
  structures meet only when their keys are equal, `require_same`);
  `ScoringRows` (bool masks over the rows: `negative_pool`, `train_tier`,
  `played` = in some TRAIN-split deck); `ScoringDecks` (evaluation decks
  as CSR over rows, int64, with deck uuids; derives `padded`,
  `member_decks` and `member_count` once); `LabelColumn` (codes per row,
  -1 = none); `GameScoringSet` (rows, decks or None, label columns, a
  `population` mask; derives `population_rows`, `labelled_rows` and
  `scored_rows` once (every row a metric reads: the negative pool, the
  population, the deck members; `score_game` reads embeddings only
  there, so a consumer may embed only them);
  `byte_count`, the bytes its tensors hold).
  `moved_to(device)` copies a set once.
- [deck_sampling.py](deck_sampling.py): `EvaluationDeckSpec` (count,
  seed, min_cards) and `deck_ordering_key` (sha256 of `f"{seed}:{uuid}"`),
  the one definition of which decks and in which order, shared with
  `intrinsic/deck_retrieval/evaluation_decks.py`; `sample_scoring_decks
  (snapshot, deck_rows, eligible, spec)`, a split's decks from a deck
  snapshot in that order, each keeping its eligible members, or None.
- [deck_auc.py](deck_auc.py): `anchor_aucs` (per-anchor Mann-Whitney:
  P(mate closer than negative), ties 1/2), `DeckAucView` and `view_masks`
  (the one definition of each view), `deck_aucs` (each deck's mean
  anchor AUC in a view), `deck_auc_work_bytes` (its working memory).
- [geometry.py](geometry.py): `nearest_centroid`, `variance_shares`,
  `effective_rank` (and `effective_rank_of_shares`), `mean_cosine`, each
  over an int64 row index tensor, each with a `*_work_bytes` estimate.
- [game_scores.py](game_scores.py): `score_game(embeddings, set) ->
  GameScores` (device tensors; `host_scalars()` is the one read, NaN
  scalars left out), the scalar-name grammar (`game_scalar_names`,
  `deck_auc_name`, `label_scalar_names`, `game_scalar_name` for
  `<game>.<scalar>`), `scalar_names_of(set)` (the names one set can
  give: deck AUC only with decks and in the views its rows fill, its own
  groupings), `macro_means` (`mean.<name>` over the games that have
  it), and `SelectionScalar(game | None, scalar)` (`parsed(name,
  games)`, `name`, `value_in(scores)`) with `selectable_scalar_names`:
  the scalars a run may pick its best checkpoint by (higher is better
  and depends on the embeddings: deck AUC, nearest centroid, effective
  rank; not majority baselines or mean cosine).
  `score_game_work_bytes(set, width, element_size=4)`: its working
  memory (below).

## How it works

**Deck AUC views** (`view_masks`): which members anchor, which rows are
mates, which are negatives (the anchor's own deck is never a negative).

| view | anchors | mates | negatives |
|---|---|---|---|
| `all` | every member | the deck's other members | the negative pool |
| `heldout_anchor` | non-TRAIN-tier members (cold start) | as `all` | as `all` |
| `train_tier` | TRAIN-tier members | TRAIN-tier members | TRAIN-tier pool rows |
| `played` | every member | as `all` | pool rows in some TRAIN deck |

`train_tier` is untouched by where untrained cards sit; `played` stops
"never played" from being what separates a deck from its negatives. A
held-out game has no TRAIN decks and no TRAIN-tier cards, so its `played`
and `train_tier` views are always absent.

**`anchor_aucs`** sorts each anchor's negative cosines once (rows that
are not negatives set to +inf, so they sort last and never count) and
counts each mate's wins and ties with two `searchsorted` calls. `deck_aucs`
runs it over every member entry in chunks of about 2^22 cosines (about
0.2 GB of work tensors at float32), so MTG fits on the device; an entry
the view does not let anchor gets no mates, scores NaN and adds nothing.

**Few device reads while scoring.** Index lists and padded decks are
derived when a set is built; loop bounds are host ints fixed then; no
mask is used to index. The one wait inside `score_game` is the SVD in
`variance_shares` (torch's `svdvals` synchronises on CUDA and ROCm), run
last; `GameScores.host_scalars()` then reads once per game. Each
statistic runs in the embeddings' dtype: float64 on the CPU matches the
old numpy code exactly; float32 on the GPU agrees with it to within
1e-5 in the tests.

**Working memory, from shapes.** Each metric has an upper estimate of
the device bytes it holds at once beyond its inputs, next to its code
(`deck_auc_work_bytes`: one chunk's work tensors, by element type;
`nearest_centroid_work_bytes`, `effective_rank_work_bytes`,
`mean_cosine_work_bytes`). `score_game_work_bytes` adds the unit rows
(kept throughout, one more `[n, D]` while they are made) and the
per-deck results to the largest one metric's, since metrics run one
after another. Nothing is measured or read from the device; a test on
the GPU checks the estimate against `torch.cuda.max_memory_allocated`.
The trainer refuses a run whose activation reserve is smaller
(`src/training/resident/run_assembly.py`). A change to a metric's work
tensors changes its estimate with it.

**Scalars** (per game): `deck_auc.<view>`, `label.<grouping>.
nearest_centroid`, `label.<grouping>.majority`, `effective_rank`,
`mean_cosine`. `score_game` scales rows to unit length first, so its
`effective_rank` is of unit rows; `EffectiveRank` reports raw vectors'.

## How to run

```python
import torch
from src.evaluation.device_scoring.deck_sampling import EvaluationDeckSpec, sample_scoring_decks
from src.evaluation.device_scoring.game_scores import macro_means, score_game
from src.evaluation.device_scoring.scoring_sets import GameScoringSet, RowSpaceKey, ScoringRows

key = RowSpaceKey(game, card_snapshot.stamp, holdout, card_snapshot.card_count)
decks = sample_scoring_decks(deck_snapshot, split_index.rows_of(Split.TEST),
                             visible_mask, EvaluationDeckSpec(count=512, seed=0))
rows = ScoringRows(key, torch.from_numpy(visible_mask), torch.from_numpy(train_mask),
                   torch.from_numpy(played_mask))
scoring_set = GameScoringSet(rows, decks, (), torch.from_numpy(test_tier_mask)).moved_to(device)
scores = score_game(embeddings, scoring_set).host_scalars()
print(scores["deck_auc.heldout_anchor"], macro_means([scores]))
```

This example scores TEST, as a final check does. In practice
`src/training/resident/game_scoring.py`'s `scoring_set_of` builds the
set from a game's card snapshot, holdout and deck snapshot, at
VALIDATION (what the trainer scores every swept round).

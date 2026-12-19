# Chunk forest shape: how big is every card's chunk tree?

**Status:** concluded
**Dates:** 2026-12-19 - 2026-12-19
**Parent:** none (feeds `plans/chunk_forest.md`, "Open in part 1") · **Branch:** `experiment/2026-12-19_chunk_forest_shape`

> Before the chunk forest is built, measure how many chunks each card's
> tree holds at each depth, in every game, so the forest's X, the
> per-card width `W_max` and the per-step slot budget `P_max` get
> starting values from data, and we learn whether any field needs a
> depth cap.

## Aim

**Problem (industry R&D: the numbers are the point).** The chunk forest
plan (`plans/chunk_forest.md`) and its companions (`step_planner.md`,
`packed_slots.md`) leave four values open "until measured":

1. **`W_max`**, the padded per-card width (`step_planner.md`, "set high
   enough that the clamp below is rare");
2. **`P_max`**, the packed slots per step (`packed_slots.md`, "first
   sized from the measure-first data read");
3. **the size of X** if every node of every card is encoded;
4. **whether any field needs a depth cap.**

There is no current value: today's X holds only depth 0 (whole card)
or depth 1 (top-level fields). The bar: each value gets a number from a
rule written below, before the full run, plus a yes/no on a depth cap.
The aim is met when every rule has produced its value from `results/`.

A secondary purpose, from the human (2026-12-19): this is a deliberately
small experiment, used to set up the pattern for running a test and
capturing its data (config → `analysis/` script → raw run directory
with provenance → summary script → `results/` → notebook).

## Background

- `plans/chunk_forest.md`, part 1, defines the tree (Shape) and lists
  this read as its first open item. `plans/resident_training.md`, V2,
  "Chunk resolution", asks for the same count under leaf splitting.
- Related earlier work: `2026-11-27_card_granularity` measured field
  density and unit counts (fields, sentences, tokens) on prototype code.
  It did not build JSON trees below the top-level field.
- No published work is needed for a count. The tree is the JSON
  document tree; a depth-k frontier is a tree cut, as in hierarchical
  chunking for retrieval (for example RAPTOR, arXiv:2401.18059, which
  embeds every level of a summary tree). That framing is why every
  node, not only leaves, may be a row of X.

## Method

**Data.** Every card binder under `data/final/cards/` on 2026-12-19,
18 games, each game's Unknown sentinel left out (it has no content).
Binder versions are recorded per game in the run's `run_info.json`.
Gundam (TEST tier) and Gwent (VALIDATION tier) are included: this read
counts the JSON structure only (no model, no labels, no scores), and
X, `W_max` and `P_max` must cover them, because round scoring and the
final check read their cards. Their rows are reported like any game's.

**The tree** (the plan's definition, implemented in
`analysis/measure.py`):
- depth 0: the root, `serialize_card_to_json(card)`;
- depth 1: one node per top-level key, `field_text(key, value)`;
- deeper: a dict value has one child per key; a list that holds any
  dict or list has one child per element; scalars, lists of scalars and
  empty containers are leaves. A top-level key holding `.`, `[` or `]`
  is not expanded.
- A deeper node's text is `field_text(concrete path, value)`, for
  example `"attacks[1].cost":["Fire"]`. Its key is the wildcard path,
  `attacks[*].cost`. Path segments below depth 1 escape `\`, `.`, `[`
  and `]` with a backslash.

**Terms.** A *frontier at depth k* is the set of a card's nodes at
depth k plus the leaves reached sooner; *all leaves* (config `-1`) is
the frontier at full depth. A card's *width* at depth k is the size of
that frontier, the number of chunks its pointers name at base depth k.
*Distinct nodes* count unique texts within one game, as X does today.
*Wildcard spelling* is a counterfactual: the same text with list
indices written `[*]`, to see how much sharing concrete indices cost.

**Measures** (per game): width at frontier depths 0-5 and all leaves
(mean, p50, p95, p99, p99.9, max, the widest card); the share of cards
deeper than each depth; nodes and distinct nodes per depth in both
spellings; the X rows and GiB (d = 768, fp16) if X held every node down
to each depth; leaves under each top-level key (p99, max); wildcard
keys repeated on a card; keys holding `.`, `[` or `]`, deeper keys that
needed escaping, and deeper keys spelt exactly like a top-level key.

**Checks** (any failure means the tree code is wrong, and the run's
numbers are not used):
- **Fixture:** before any binder is read, `tree_of` runs on a
  hand-written card covering the definition's cases (top-level keys
  holding `.` and `[`, a list mixing a dict and a scalar, nested lists,
  a list of scalars, an empty dict, nested keys needing escapes of `.`,
  `[`, `]` and a backslash). Its node
  texts and wildcard keys must equal the ones written out by hand in
  `measure.py` (`FIXTURE_TEXTS`). This is the check on depth 2 and
  below.
- **Structure, per card:** a separate depth-first count from the
  definition (it shares `is_expandable` and the special-character rule
  with the tree, so the fixture covers those) must give the same nodes, leaves and deepest depth as the
  breadth-first tree, and the width must never shrink as the frontier
  depth grows.
- **Today's chunkers, per card:** the depth-0 text (built with
  `serialize_card_to_json`) must equal `WholeCardChunker`'s chunk, and
  the depth-1 texts `FieldChunker`'s, in order. Depth 1 is spelt with
  the same `field_text` call as `FieldChunker`, so this check only
  confirms that depth 0 and 1 match what X holds today; it is not
  independent evidence for the deeper levels.

**Predictions** (written before the full run; see the Log for what the
pilot showed):
- **C:** the fixture passes, and every game has zero mismatches on all
  three per-card checks.
- **P1, depth:** at least 99% of each game's cards are no deeper than 4
  (config `deep_card_threshold`). The deepest trees are MTG's and
  Pokemon's. P1 feeds no rule directly: if it is refuted, the plan's
  `D_max` (the deepest tree, which sizes `ForestShapes`' per-depth
  frontier table) is larger than expected, and that is a second
  argument for a depth cap.
- **P2, width:** the all-leaves width at p99.9 is at most 256 in every
  game, with MTG the widest.
- **P3, concrete indices:** over all games, distinct concrete texts at
  depth 2 and below are less than 1.5× the wildcard-spelt count.
- **P4, X:** every node of every game fits in under 4 GiB (d = 768,
  fp16).
- **P5, spelling:** at most 5 top-level keys across all games hold `.`,
  `[` or `]`, and no deeper key is spelt like a top-level key.

**Decision rules** (applied by `analysis/summarise.py` into
`results/sizing.csv`), each at frontier depths 1, 2 and all leaves:
- **`W_max`** = the smallest power of two at or above the largest
  p99.9 width over games. The share of each game's cards that would be
  clamped is reported next to it.
- **`P_max`** = the smallest power of two at or above B (1,024) × the
  largest mean width over games (a step drawn from one game, the worst
  case for a single-game step).
- **X:** if every node of every game passes 4 GiB (a quarter of the RX
  6800's 16 GB), X at full depth needs a depth cap or the feature
  cache's tiers.
- **Dominion** is left out of the maximum for `W_max` and `P_max` (the
  standing rule: it is reported apart, never decides a verdict); its
  own widths and clamp share are still reported. `sizing.csv` names the
  deciding game.
- **Depth cap:** a top-level key is flagged when its leaf count at
  p99, over the cards that hold it, passes 32 (config
  `leaf_heavy_key_threshold`). A flagged key is a candidate for a
  per-key cap; the decision goes to the plan.

**Known confounds and limits.** Node counts are of texts, not tokens:
encoding cost and ModernBERT's input limit are not measured here.
Distinct counts are within a game; the feature cache shares texts
across games, so the run-wide X can only be smaller than the sum. The
escaping rule and the masked-chunk spelling are the plan's draft and
may change at the tree chunker's skeleton.

**Cost.** Under 2 minutes of CPU and well under 100 MB of disk (the
2-game pilot took 7 s). One run; no seeds (the read is deterministic).

## Recipe

- Needs only the card binders, `data/final/cards/<game>.jsonl`.
- Commands, from the repo root, with the ROCm venv
  (`C:\Users\ender\Projects\venvs\tcg-rocm`):

  ```
  PYTHONPATH=. python experiments/2026-12-19_chunk_forest_shape/analysis/measure.py \
      --config experiments/2026-12-19_chunk_forest_shape/configs/measure.yaml
  PYTHONPATH=. python experiments/2026-12-19_chunk_forest_shape/analysis/summarise.py \
      --run data/runs/2026-12-19_chunk_forest_shape/measure
  ```

- `measure.py` writes the raw tables to
  `data/runs/2026-12-19_chunk_forest_shape/measure/` (not in git):
  `cards.csv.gz` (one row per card), `keys.csv` (one row per game and
  wildcard key), `distinct_nodes.csv`, `run_config.yaml` (the config as
  run) and `run_info.json` (commit, dirty flag, Python, platform, start
  and end, exit status, binder versions, control results).
  `summarise.py` writes `results/`. `configs/measure.yaml` is replaced
  by the run's `run_config.yaml` after the run.

## Log

### 2026-12-19 17:30 · Design
What: wrote `configs/measure.yaml`, `analysis/measure.py` and
`analysis/summarise.py`; branch `experiment/2026-12-19_chunk_forest_shape`
from `main` at 86425ad.
Why: the chunk forest plan's first open item; the human asked for a
small experiment that sets up the run-and-capture pattern, to run while
they are away (non-interactive: `experiment-critic` in design mode
stands in for approval).
Seen: -

### 2026-12-19 17:36 · Pilot (code check, Dominion and Pokemon)
What: ran `measure.py` and `summarise.py` on Dominion and Pokemon into
the session scratchpad (not kept), to check the scripts end to end.
Why: catch bugs before the full run.
Seen: zero control mismatches in both games; 7.2 s. Before the
predictions were written I saw these pilot figures: Dominion 817
cards, 4,108 nodes; Pokemon 17,031 cards, 379,396 nodes, depth-2
distinct 20,315 concrete against 19,779 wildcard-spelt, depth-3 21,389
against 19,132. P3 was written after seeing the Pokemon ratio (about
1.03-1.12), so P3 is not a blind prediction for Pokemon.

### 2026-12-19 17:55 · Design review (experiment-critic, design mode) and revisions
What: ran `experiment-critic` once. No concern blocked the launch. It
confirmed that `measure.py` follows the plan's Shape section, including
frontier sizes past the deepest tree. Concerns, and the response to
each:
1. *The control could not fail:* depth 0 was compared with itself, and
   depth 1 is built by the same call as `FieldChunker`. Response: the
   root is now built with `serialize_card_to_json`. Added a
   hand-written fixture card with expected texts, and per-card
   structure checks (an independent depth-first count, and width never
   shrinking). The Method now says what the chunker check does and does
   not show.
2. *Provenance:* the code was uncommitted, no library versions were
   recorded, and `run_info.json` was written only on success.
   Response: the experiment is committed before the full run.
   `run_info.json` now records the PyYAML version (matplotlib only in
   `summarise.py`) and is written on failure too, with the error.
3. *Status said "running" before launch.* Response: set back to
   proposed until the full run starts.
4. *Decision rules:* Dominion could decide `W_max`/`P_max`, and P1 fed
   no rule. Response: Dominion cannot decide (`sizing.csv` names the
   deciding game), and P1 now says what refuting it changes.
5. *Two quantile methods.* Response: both scripts now use nearest-rank.
Re-ran the 2-game pilot after the changes: the fixture passes, and
there are zero mismatches on all checks.

### 2026-12-19 18:05 · Design re-check (experiment-critic) and launch
What: re-ran `experiment-critic` on the revision. It found the five
responses adequate and checked `FIXTURE_TEXTS` by hand. Nothing blocked
the launch. Three remaining points, all taken: the script now leaves
Dominion out of the sizing maximum instead of leaving it to a manual
re-apply; the fixture gained nested lists, a top-level `[` key, and a
nested key escaping `[`, `]` and a backslash; and the structure check
is no longer described as fully independent. Committed, then the full
run was launched (next entry).
- 2026-12-19 18:10 · full run `measure` done: exit 0, 34.3 s, commit
  491bdd1, `dirty: false`, 18 games, 107,612 cards. Fixture passed;
  zero mismatches on all three per-card checks in every game. Raw:
  `data/runs/2026-12-19_chunk_forest_shape/measure/` (`console.log`,
  `run_info.json`). `configs/measure.yaml` replaced by the run's
  `run_config.yaml`. (No bench note: a 34-second run with no
  `lab_technician`.)

### 2026-12-19 18:20 · Summary and figure revision
What: ran `summarise.py`. The first `frontier_p99.png` cycled 10
colours over 18 games, so lines overlapped. `plot` now draws the 5
games whose width changes past depth 1 in colour, with p99 solid and
p99.9 dashed, and the 13 flat games in grey. Regenerated; no numbers
changed.
Seen: the results below. Found by hand while reading them:
`results/distinct_nodes.csv` shows 3 fewer distinct roots than cards.
That is 3 pairs of cards with byte-identical `raw_content` under
different uuids: Flesh and Blood "Olé" (7e145738…, cb79e7e5…), Union
Arena "Sung Jinwoo" (08eb8e63…, 65e35aaa…) and Dragon Ball Masters
"Videl" (001bab83…, dfb0c6c9…). The uuids were found with a one-off
query over the binders, not saved as a file. See Open questions.

### 2026-12-19 17:56 · Conclusion check (experiment-critic, conclusion mode) and corrections
What: the human reviewed and accepted the results; ran
`experiment-critic` once in conclusion mode. Every number checked
traces to `results/` or the run directory; nothing needed fixing before
concluding. Its minor points, and the response to each:
1. *Log clock times.* `run_info.json` records the full run from
   22:42:29 to 22:43:04 UTC, which is 17:42-17:43 Eastern (the
   machine's zone). The times of the entries "17:55 · Design review",
   "18:05 · Design re-check and launch", the "18:10" run line and
   "18:20 · Summary and figure revision" above were estimates, and
   wrong: both critic passes came before 17:42, the run was at 17:42,
   and the summary soon after it. Their order is right (the run is
   at the re-check commit 491bdd1). The entries are left as written;
   this entry corrects them.
2. *"Fixture passed" is implied, not recorded.* `check_fixture()`
   raises before any binder is read, so exit 0 means it passed. Next
   time the pattern should write a `fixture: passed` field into
   `run_info.json`.
3. *Empty CSVs did not say which checks they cover.* `summarise.py` now
   names the checks in `key_spelling.csv` and `leaf_heavy_keys.csv`.
   Regenerated; no numbers changed.
4. *The duplicate uuids are only in prose.* Accepted: the follow-up is
   in `src/data_refinement/card_binder/TODO.md`.
5. *Status was set to concluded before the check ran.* Ordering only.

## Results

All numbers are from `results/` (generated by `analysis/summarise.py`
from the run above). n = every card of every binder, one deterministic
pass, so there is no seed noise. Widths are chunks per card; X is
counted in rows (distinct texts within a game) and GiB at d = 768,
fp16.

**The cards are nearly flat** (`depth_profile.csv`, `frontier_p99.png`).
In 13 of 18 games no card has any node below depth 1: every top-level
value is a scalar, a list of scalars or empty. Depth below 1 exists only
in:

| game | share of cards deeper than 1 | deepest | what expands (`expanding_keys.csv`: leaves p99, max) |
|---|---|---|---|
| MTG | 95.3% (2.6% deeper than 2) | 3 | `legalities` (p99 2 leaves), `card_faces` (896 cards, p99 14, max 20) |
| Pokemon | 85.5% (also 85.5% deeper than 2) | 3 | `attacks` (14,499 cards, p99 10, max 16), `abilities`, `weaknesses`, `resistances` |
| Slay the Spire 2 | 18.2% (0.17% deeper than 4) | 5 | `upgrade`; `type_variants` on one card (Mad Science, 25 leaves) |
| Hearthstone | 2.6% | 2 | `runeCost` (p99 3) |
| Flesh and Blood | 2.0% | 2 | `back_face` (108 cards, p99 5, max 7) |

**Width** (`frontier_by_game.csv`). At base depth 1 (today's fields)
the mean width runs from 4.0 (Dominion) to 14.3 (Digimon); the p99.9
maximum over games is 20 (Digimon). At all leaves only Pokemon widens
much (mean 11.1 → 16.5, p99 14 → 23, max 34, Greninja V-UNION); MTG's
p99 goes 15 → 23 only through its 2.6% of multi-face cards (max 29, Who
// What // When // Where // Why). The p99.9 maximum at all leaves is 35:
Slay the Spire 2's Mad Science, one card. With 595 cards, nearest-rank
p99.9 is that game's maximum; without it the maximum is Pokemon's 26.

**X size** (`distinct_nodes.csv`, row ALL). Today's depth-1 X (roots
plus fields) is 314,808 rows, 0.45 GiB. Every node of every tree is
363,547 rows, 0.52 GiB: the forest adds 15.5% rows. Distinct texts
under the concrete spelling are 1.024× the wildcard-spelt count at
depth 2 and 1.107× at depth 3 (Pokemon's attacks are most of it).

**Keys** (`repeated_keys.csv`, `key_spelling.csv`,
`leaf_heavy_keys.csv`). Repeated wildcard keys on one card are real
only in MTG (`card_faces[*]` and its fields, up to 5 per card, on all
896 multi-face cards) and Pokemon (`attacks[*]` and its fields, up to 4,
on 60% of the 14,499 cards with attacks; `abilities[*]` on 9 cards).
Slay the Spire 2 repeats `riders[*]` on its one deep card. No top-level
key holds `.`, `[` or `]`; no deeper key needed escaping; no deeper key
is spelt like a top-level key. No top-level key passes 32 leaves at
p99.

**Predictions** (Method), judged:

| | prediction | result | verdict |
|---|---|---|---|
| C | checks pass | fixture passed; 0 mismatches, 0 structure mismatches, 0 shrinking widths, all games (`control.csv`) | held |
| P1 | ≥ 99% of each game's cards no deeper than 4; deepest are MTG and Pokemon | 99.83% for Slay the Spire 2, 100% elsewhere; deepest is Slay the Spire 2 (5), MTG and Pokemon only 3 | first part held; second refuted |
| P2 | all-leaves p99.9 ≤ 256; MTG widest | max p99.9 35; widest is Slay the Spire 2 at p99.9 (one card), Pokemon at p99 and max | first part held; second refuted |
| P3 | concrete < 1.5× wildcard below depth 1 | 1.024 (depth 2), 1.107 (depth 3) | held (not blind for Pokemon, see Log) |
| P4 | all nodes < 4 GiB | 0.52 GiB | held |
| P5 | ≤ 5 top-level keys with `.`/`[`/`]`; no look-alike deep keys | 0 and 0 | held |

**Decision rules applied** (`sizing.csv`; Dominion left out of every
maximum and decides none):

| value | base depth 1 | all leaves (`-1`) |
|---|---|---|
| `W_max` (pow2 ≥ max p99.9) | 32 (Digimon 20); 0 cards clamped | 64 (Slay the Spire 2, 35); 0 cards clamped |
| `P_max` (pow2 ≥ 1,024 × max mean) | 16,384 (Digimon 14.29 → 14,633) | 32,768 (Pokemon 16.52 → 16,917) |
| padded slots at `W_max` (B × `W_max`) | 32,768 | 65,536 |
| X, every node | | 0.52 GiB: under the 4 GiB bar, no cap or tiering needed |
| depth cap | | no key flagged |

The power-of-two rounding roughly doubles `P_max` over the need
(16,917 → 32,768). The rule was fixed in advance, so it stands here;
the plan may prefer the measured need plus a reserve.

## Conclusions

Reviewed and accepted by the human on 2026-12-19.

- **Problem: met.** Each open value has a number from the rule written
  before the run (`results/sizing.csv`):
  - `W_max` is 32 at base depth 1 and 64 at all leaves, with no card
    clamped;
  - `P_max` is 16,384 and 32,768 at B = 1,024;
  - X holding every node is 0.52 GiB, under the 4 GiB bar;
  - no depth cap is needed.

  Scope: today's 18 binders (2026-12-19 versions in `run_info.json`),
  one deterministic pass, so there is no seed noise. The `P_max` rule's
  power-of-two rounding about doubles the measured need (16,917 →
  32,768).
- **Further finding: the JSON tree adds little granularity below the
  field.** Evidence: `depth_profile.csv`, `expanding_keys.csv` and the
  ALL rows of `distinct_nodes.csv`.
  - 13 of 18 games have no node below depth 1.
  - Full expansion adds 15.5% rows to X.
  - Only Pokemon's attacks and MTG's card faces widen many cards.
  - Long text fields stay whole leaves under the plan's definition.

  So sub-field work that is about text needs text splitting, which the
  tree chunker does not do. This is a reading of the counts, not a
  tested claim about training quality.
- **Further finding: the key rules.** Evidence: `key_spelling.csv` and
  `repeated_keys.csv`.
  - Today's data never needs the escaping rule.
  - The one-chunk-per-key assumption breaks only for MTG `card_faces[*]`
    and Pokemon `attacks[*]` / `abilities[*]` (and one Slay the Spire 2
    card).

**Promoted to:**
- `plans/chunk_forest.md`, "Open in part 1" and "Open": the measured
  numbers, with a link here, replace "Measure first";
- `plans/step_planner.md`: the `W_max` starting value;
- `plans/packed_slots.md`: the `P_max` starting value;
- `src/data_refinement/card_binder/TODO.md`: the three duplicate cards.

## Open questions

- Is the forest worth building in full now, given how flat the data
  is? Alternatives: build it for Pokemon and MTG's multi-face cards
  only, or put sentence-level text splitting into the definition.
  This is a question for an `architect` session on the plan.
- Do the long text leaves need a cap on characters or tokens? This read
  counted nodes, not tokens (Method, limits).
- The 3 byte-identical duplicate cards: what did ingestion do there
  (Unicode forms of "Olé"? a reprint?), and should the binder merge
  them?

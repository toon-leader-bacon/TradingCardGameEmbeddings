# Head bank deduplication: options for discussion

Status: **options, not a plan** (2026-12-29), for a discussion with the
user; the chosen tier becomes an architect plan (low) or an experiment
(medium, high). Related: `src/training/TODO.md` "Standardize dojo head
shapes"; `experiments/2026-12-29_step_program_parity` (open notebook).

## Today: 18 banks for 152 dojos

A head bank is one batched pass over every head of one `HeadShape`
(grader, reduction, parameter shapes, loss settings, answer layout;
`src/dojos/resident/head_shapes.py`). The parity config's 18 shapes
(the program assembly's "lesson budgets" log line, B 1,024):

| family | banks | what differs | lessons a step |
|---|---|---|---|
| `ClassReadout` (cross-entropy), MLP 256 -> 256 -> C | 7 | only C: 3, 5, 9, 10, 14, 16, 17 classes | 460 |
| `RegressionReadout` (MSE), MLP -> 1 | 1 | - | 321 |
| `MaskedVectorReadout` (masked MSE), MLP -> 48 | 1 | - | 149 |
| `MultiLabelReadout` (BCE), MLP -> 12 | 1 | - | 26 |
| `OptionChoiceReadout` (options pick) | 1 | - | 16 |
| contrastive objectives, parameterless (`InfoNceObjective` per style or layout, and `OddOneOutStyle`) | 7 | lesson layout and answer shape: single card (clique, star), missing card, cross slice, slice match, card in contexts; odd one out | 440 |

What a bank costs: in graph mode the whole step's GPU time is ~10 ms
and the replay replays every bank every step (`StepGraph`: "every bank
is graded", the fixed shape capture needs). On the host, each shape is
its own lesson block with its own lesson budget in the composer and the
builder; a draw whose block fills stops before its cards do, which is
the "filled a lesson block before their cards" warning (256 a run) and
part of the wasted room (0.59 examples a card against the runway's
0.67). Fewer, larger blocks pool that room.
**We do not yet know what one bank costs on the GPU**: the first step of
any tier is a per-bank GPU timing (a torch profiler pass over one eager
mixed step, kernels grouped by bank), so the gain is measured, not
guessed. The contrastive banks are parameterless: their cost is their
similarity matrices, and merging two of them into one matrix can cost
*more* (sum of n_i^2 against (sum of n_i)^2) unless the merged grader
stays block-wise.

## Low: pad within a loss family (exact, engineering only)

Merge banks whose loss is the same function up to a width, by padding
the output width and masking, so every dojo's loss and gradients are
unchanged (up to float rounding). No experiment needed beyond an
equality test and the step-time measurement.

- **Class readouts, 7 -> 1.** One bank of width 17; each head's logits
  past its class count are set to -inf before the cross-entropy (a
  per-head constant mask). The softmax over the real classes is the
  same; the padded rows of the last layer get no gradient. Baselines
  (class priors) are per dojo already.
- **Regression into masked vector, 2 -> 1.** A MSE regression is a
  masked-vector readout of width 1 with its one column always observed
  (`MaskedVectorLoss`: observed squared error over observed count; the
  regression's z is standardized the same way). Pad to 48 with the mask
  on column 0 only. Huber regressions stay apart (settings differ), or
  the masked-vector loss gains the loss kind as a per-head setting.
- **Multi-label stays** (BCE: its own loss), unless the next tier.

Result: metric banks 11 -> 4 (class, masked MSE, multi-label, options),
18 -> 11 in all. Cost: padded matmul columns (17 wide for a 3-class
head; negligible at 256 hidden). Risk: low; an equality test per merged
family pins it.

## Medium: one readout per reduction, one InfoNCE layout (small model change)

Changes what is computed, so it needs the parity notebook's measures
(diet loss per family, deck AUC, seed drift) before it becomes a
default.

- **A vector readout with per-column loss groups.** One bank for every
  `CardReduction` readout: width = the widest head, each head's columns
  tagged with a loss (softmax group, BCE, MSE) and a mask. Class,
  multi-label, masked-vector and regression all become one bank: metric
  banks 4 -> 2 (vector readout, options pick).
- **One contrastive lesson layout.** Express every InfoNCE style as
  "anchor reads, candidate reads, positive mask, scope" with R padded to
  the widest style, graded block-wise per scope (segmented, so no
  cross-style matrix is ever built). Contrastive banks 7 -> 1 or 2.
- **Optional: the hidden layer shared per family.** One 256 -> 256 trunk
  shared by all heads of a bank, a per-dojo last layer. Fewer
  parameters and one large matmul instead of H small ones; it changes
  learning (the trunk is shared across tasks), so it is an arm, not a
  default.

Result: ~18 -> 3-4 banks. Cost: a grader rewrite per family and lesson
writers emitting the common layout; padding grows host-side arrays.

## High: heads as a research question (experiment series)

"How do dojo heads affect embedding training time and quality?" is
open in this project, and the step program makes it cheap to ask: the
heads are banks, swappable per run. Candidate arms, one experiment
each, judged by diet loss, deck AUC, label-probe recovery and
unseen-game transfer (Gwent), with ms/step beside:

- **Head capacity:** linear heads (no hidden layer) vs today's MLP vs a
  wider MLP. Weaker heads push more of each task into the shared
  embedding; the SimCLR projection-head result (Chen et al. 2020,
  arXiv:2002.05709) says a head can also *protect* the embedding from
  task-specific detail. Which way it goes here is the question. The
  knob-sweep finding (trained-game AUC rose, transfer fell with
  capacity; `experiments/2026-11-22_resident_knob_sweeps`) makes this a
  likely lever for transfer.
- **Prototype heads:** every class, label or option as a learned
  vector in one shared table, scored by cosine against the card's
  embedding (metric dojos become contrastive against prototypes). One
  bank for every classification-like dojo; heads become rows of one
  table; new games add rows, not heads.
- **Text-anchored prototypes:** prototypes from the frozen text encoder
  of the label's name ("Rare", "Spell School: Fire"), trained or frozen:
  label meaning shared across games (cross-game rarity is the obvious
  case), in the spirit of CLIP's text-side classifiers (Radford et al.
  2021, arXiv:2103.00020).
- **One conditioned head:** a task embedding per dojo modulating one
  shared head (FiLM, Perez et al. 2017, arXiv:1709.07871). One bank for
  everything; the most general, the furthest from today.

The low tier is a prerequisite for measuring any of these cleanly (it
takes bank count out of the timing), and the per-bank GPU timing is the
first step of all three.

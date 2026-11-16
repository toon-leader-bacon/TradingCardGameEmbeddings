# resident_training

Status: in progress, no code yet. The design is in
`plans/resident_training.md`.

`ResidentTrainer` trains the single-card embedding head on tensors that
already sit on the device. Before step 1, each game's cards are turned
into V text variants and encoded once into X `[n, V, d]` (pooled frozen
features). The positive structures (real decks and/or teacher neighbours)
and, for the KL loss, the teacher target vectors are stored as index and
value tensors. A step is then integer sampling, one gather, the head's
forward pass, a loss and an optimizer step: no per-card Python objects,
no text and no feature-cache lookups. Its output is an encoder
checkpoint in the object trainer's format, plus `model_spec.yaml`.

## Positive structures

Both are CSR over card rows: `offsets [groups + 1]`, `members [m]`. A
**group** is a set of cards that are positives for each other.

- **Decks (`DeckGroups`) are cliques.** One group per deck; its members
  are the deck's distinct cards visible in the split. Every pair of a
  group's cards is positive.
- **Teacher neighbours (`NeighbourLists`) are stars.** One group per
  anchor card (`anchors[g]`); its members are that anchor's teacher
  neighbours. Only anchor–neighbour pairs are positive, in both
  directions. Neighbour–neighbour pairs in the same group are neither
  positive nor negative: two neighbours of one anchor can be far from
  each other.

A run may use both kinds. Each (game, positive kind) pair is a
**source** (`mtg.decks`, `mtg.teacher_neighbours`) with its own diet
weight, sampler and loss; a game's sources share its one X. Each step
draws one source, so a batch holds one game and one kind.

## One training step

1. **Pick groups.** Draw G groups uniformly: decks (`DeckGroups`) or
   anchor cards (`NeighbourLists`).
2. **Pick members.** From each group take k cards: k distinct members of
   a deck, or the anchor plus k − 1 distinct neighbours. The batch is
   exactly B = G × k rows; groups too small for k were dropped when the
   structures were built.
3. **Gather.** Each row draws a variant slot (TRAIN: from
   `variant_weights`; TEST: slot 0), and the rows are gathered as
   `X.features[rows, slots]` → `[B, d]`.
4. **Forward once.** The student head runs once → S `[B, D]`,
   L2-normalised; the logits are `S Sᵀ / τ`, `[B, B]`.
5. **Masks, not extraction.** Each group's k cards sit in a known block
   of the batch, so two boolean `[B, B]` masks say which pairs are
   positive and which are negative; nothing is re-extracted. Positives
   follow the group's shape: a deck is a **clique** (every pair of its
   cards is positive), a teacher neighbour group is a **star** (only
   anchor–neighbour pairs are positive; neighbour–neighbour pairs are
   neither positive nor negative). Self-pairs and two rows of the same
   card are neither.
6. **Loss.** InfoNCE scores each (row, positive) pair against that row's
   negatives and averages; the KL loss instead compares each row's
   student softmax over the batch with the teacher's. Every row is an
   anchor, and every row is a negative for the other groups, so one
   forward pass of B rows yields B anchors with about B negatives each.

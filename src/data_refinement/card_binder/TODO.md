# TODO

## Three duplicate cards (byte-identical raw_content, two uuids)

Found by `experiments/2026-12-19_chunk_forest_shape` (2026-12-19): Flesh
and Blood "Olé" (7e145738-787c-4841-b6d0-30576fcd9e99,
cb79e7e5-6a7b-45b2-9729-e77ff43fb10c), Union Arena "Sung Jinwoo"
(08eb8e63-0779-4ab3-bf91-0f17b5ba4817,
65e35aaa-17ae-4bdf-8163-35cd82e88f16) and Dragon Ball Masters "Videl"
(001bab83-1add-4bea-add0-464108e767d6,
dfb0c6c9-82ea-421b-8adb-e2878fb7cc0d). One card, one entry: find why
ingestion minted two uuids (Unicode forms of the name? a reprint row?),
fix the ingestion stage, and re-ingest.

## Store the binder as Arrow instead of JSONL (someday, not urgent)

`CardShelf` loads a game's whole binder into memory today. That fits
now (MTG is about 35k cards), but would not if we ingest custom cards
people post online, which could bring MTG to millions. An Arrow IPC
file, memory-mapped, would let training read only the cards it touches.

Motivation:
1. Learning Arrow beyond the training snapshots (`../snapshots/`).
2. Scale: an in-memory binder stops working at millions of cards.

Starting point: the card snapshot (`cards.arrow`, in
`../snapshots/`) is already a level-2 Arrow file of the
binder, one row per card, with the row number as the card index. An
Arrow binder would add a `raw_content` column to it and a `CardLookup`
implementation over it; deck snapshots keep their indices unchanged.

## Move the six tcgjson games to tcgcsv (high priority)

tcgcsv (`tcgcsv/`) mirrors the same TCGplayer catalog as tcgjson, but
daily; our tcgjson release is from 2026-08-31. Compared 2026-11-07 on
Lorcana, One Piece and Riftbound: tcgcsv has 5-24% more card products
(whole new sets: Hyperia City, Radiance), never fewer, and the same
game fields (tcgjson adds only releaseDate and detailNote, neither game
text). Where values differ tcgcsv is the newer fix (Riftbound names
"Darius, Trifarian", bracketed keywords "[ACCELERATE]").

Work for the switch:
1. Add the six category ids to `CATEGORY_IDS` in
   `src/data_retrieval/tcgcsv/downloader.py` (Digimon 63, One Piece 68, Lorcana 71, Star Wars Unlimited 79, Union Arena 81,
   Riftbound 89).
2. Rewrite each spec for tcgcsv's extendedData names ("Cost Ink", not
   "costInk"); One Piece rarity is a code ("SR"); list fields are one
   ";"-joined string ("Straw Hat Crew;Supernovas"), so LIST fields need
   splitting.
   (`tcgcsv/catalog.py` already reads Riftbound's "Card Type" spelling.)
3. Re-ingest the binders (re-ingest, don't migrate), then rename the
   pipeline source-neutral and retire `src/data_retrieval/tcgjson/`.

Yu-Gi-Oh is not part of this: it moved to YGOPRODeck's card table
(`ygoprodeck/`, 2026-11-07), since tcgcsv has no Level/Rank and the
decks name cards by passcode.

## Yu-Gi-Oh: YGOPRODeck's temporary pre-release ids

After the 2026-11-07 rebuild, 0.30% of Yu-Gi-Oh deck card copies (in
2.1% of decks) are Unknown. Most are 9-digit ids such as `101305096`,
which look like the ids YGOPRODeck gives a card before it has a passcode
(not checked); `cards.csv` would list such a card under its real
passcode since. A mapping from old
temporary ids to passcodes would recover them, if one can be found.

## Take `legalities` out of the MTG card that gets embedded

User, 2026-12-15. Format legality is not part of what a card *is* for
the embedding model; it is a good label for a metric. The Scryfall binder
keeps it today, collapsed to legal formats by status
(`scryfall/ingestion_stage.py`, `_legal_formats_by_status`). Move it out
of `raw_content` into a per-card legality metric (aggregates and labels
go in metrics; re-ingest, don't migrate). Knock-ons: the MTG deck mask
`("set", "legalities")` in `src/utils/chunk_inputs/deck_masks.py` loses
a key; the binder, chunk snapshots and every MTG X rebuild (heavy).
Open: the Pokemon binder also keeps `legalities`; ask whether the same
rule applies there.

## tcgjson follow-ups (until the move to tcgcsv above)

- **Unclosed tags.** If `clean_rules_text` meets an unclosed tag without
  a following `[` (`<stong text<br>`), its optional `>` lets the match
  swallow the text up to the next tag; add a test and tighten `_TAG` when
  one is seen.
- **Shared mirroring.** The pool-mirroring logic (`_store_group`,
  `_existing_card`, `_delete_untaken_cards`) exists in `hearthstonejson/`
  and `tcgjson/`; extract a shared helper when a third stage needs it.

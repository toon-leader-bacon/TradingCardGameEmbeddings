"""The index tensors one game is scored on: which rows play which role,
the evaluation decks as CSR over rows, and label columns.

Rows are integers in some row space the driver chose (in practice a card
snapshot's row order); nothing here knows cards, models or holdouts. Every
tensor of one set lives on one device; builders run on the CPU and
`moved_to` copies once. Everything a round of scoring would otherwise
compute from a mask (index lists, padded decks) is derived here, once, on
the CPU, so scoring a round reads nothing back from the device until its
scalars are wanted.
"""

import dataclasses
from dataclasses import dataclass
from uuid import UUID

import torch

from src.data_refinement.snapshots.stamps import CardSnapshotStamp
from src.schema.game_id import GameId
from src.schema.holdout import HoldoutSpec


@dataclass(frozen=True)
class RowSpaceKey:
    """Which row space a scoring set indexes: one game's card snapshot rows
    under one holdout. Two structures meet only when their keys are equal
    (the scorer cannot import training's CardRows; this is its stand-in
    for CardRows.require_same_rows). The snapshot stamp fixes the rows'
    cards, so row_count stands in for comparing every card uuid.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError if row_count < 1.
    """

    game: GameId
    snapshot_stamp: CardSnapshotStamp
    holdout: HoldoutSpec
    row_count: int

    def __post_init__(self) -> None:
        if self.row_count < 1:
            raise ValueError(f"row_count must be >= 1, got {self.row_count}")

    def require_same(self, other: "RowSpaceKey", what: str) -> None:
        """Refuse a structure built against another row space.

        Inputs: other (that structure's key), what (names it in the
            message). Output: none. Side effects: none.
        Exceptions: ValueError naming what and the first field that differs.

        Example:
            >>> scoring_set.rows.key.require_same(key_of_inputs, "mtg's X")
        """
        for field in dataclasses.fields(self):
            mine, theirs = getattr(self, field.name), getattr(other, field.name)
            if mine != theirs:
                raise ValueError(
                    f"{what} has another {field.name} ({theirs}) than the scoring "
                    f"set ({mine})"
                )


@dataclass(frozen=True, eq=False)
class ScoringRows:
    """One game's row roles, each a bool [key.row_count] tensor on one device.

    key: the row space the masks index.
    negative_pool: rows that may be a deck's negative (the driver's view of
        the split; the sentinel row off).
    train_tier: rows whose card is TRAIN-tier (the TRAIN_TIER view's rows;
        everything else anchors the HELDOUT_ANCHOR view).
    played: rows that appear in at least one TRAIN-split deck of the game
        (the PLAYED view's negatives). Not GameCoverage's "covered":
        teacher neighbours do not count, and no k-drop applies.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError unless all three are bool [key.row_count]
        tensors on one device.
    """

    key: RowSpaceKey
    negative_pool: torch.Tensor
    train_tier: torch.Tensor
    played: torch.Tensor

    def __post_init__(self) -> None:
        # Validate: three bool masks over the key's rows, on one device
        _require_row_masks(
            self.key,
            {
                "negative_pool": self.negative_pool,
                "train_tier": self.train_tier,
                "played": self.played,
            },
        )

    @property
    def game(self) -> GameId:
        """The key's game. Inputs: none. Output: GameId. Side effects:
        none. Exceptions: none."""
        return self.key.game

    @property
    def row_count(self) -> int:
        """n, the rows in the game. Inputs: none. Output: int.
        Side effects: none. Exceptions: none."""
        return self.key.row_count

    def moved_to(self, device: torch.device) -> "ScoringRows":
        """These masks on device (copies; self unchanged).

        Inputs: device. Output: ScoringRows. Side effects: none.
        Exceptions: none.

        Example:
            >>> rows.moved_to(torch.device("cuda")).played.is_cuda
            True
        """
        return ScoringRows(
            self.key,
            self.negative_pool.to(device),
            self.train_tier.to(device),
            self.played.to(device),
        )


@dataclass(frozen=True, eq=False)
class ScoringDecks:
    """Evaluation decks as CSR over rows: deck g's members are
    members[offsets[g]:offsets[g + 1]], distinct, at least 2 per deck. The
    shape of training's CsrRows, repeated because the scorer may not
    import training; int64 because torch indexes with int64.

    offsets: int64 [g + 1], starting at 0.
    members: int64 [m], m = offsets[-1].
    deck_uuids: one per deck, in deck order (per-deck CSVs, paired
        comparison across encoders scored on the same decks).
    Derived once at construction (not constructor arguments):
    padded: int64 [g, largest deck], each deck's members, -1 padded.
    member_decks: int64 [m], each member entry's deck.
    member_count: m, a host int.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError if offsets and members disagree, a deck has
        fewer than 2 members, there are no decks, deck_uuids does not hold
        one uuid per deck, or the tensors are on two devices.
    """

    offsets: torch.Tensor
    members: torch.Tensor
    deck_uuids: tuple[UUID, ...]
    padded: torch.Tensor = dataclasses.field(init=False)
    member_decks: torch.Tensor = dataclasses.field(init=False)
    member_count: int = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        # Validate: a CSR of >= 2-member decks, one uuid per deck
        sizes = _require_deck_csr(self.offsets, self.members, len(self.deck_uuids))

        # Derive the padded view and each entry's deck, once
        padded, member_decks = _padded_view(self.members, sizes)
        object.__setattr__(self, "padded", padded)
        object.__setattr__(self, "member_decks", member_decks)
        object.__setattr__(self, "member_count", int(self.members.shape[0]))

    @property
    def deck_count(self) -> int:
        """g, the decks. Inputs: none. Output: int. Side effects: none.
        Exceptions: none."""
        return len(self.deck_uuids)

    def moved_to(self, device: torch.device) -> "ScoringDecks":
        """These decks on device (copies; the derived tensors rebuilt from
        the copies on construction). Inputs: device. Output: ScoringDecks.
        Side effects: one host read of offsets when device is not the CPU.
        Exceptions: none.

        Example:
            >>> decks.moved_to(torch.device("cuda")).members.is_cuda
            True
        """
        return ScoringDecks(
            self.offsets.to(device), self.members.to(device), self.deck_uuids
        )


@dataclass(frozen=True, eq=False)
class LabelColumn:
    """One grouping's labels over rows.

    grouping: what the rows are grouped by (e.g. "class"); names the
        label scalars ("label.<grouping>.nearest_centroid").
    codes: int64 [n]; -1 = the row has no label, else an index into names.
    names: the label texts, names[code].

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError for an empty grouping, codes that are not a 1-D
        int64 tensor, or a code outside [-1, len(names)).
    """

    grouping: str
    codes: torch.Tensor
    names: tuple[str, ...]

    def __post_init__(self) -> None:
        # Validate: a named grouping, codes in range
        _require_label_codes(self.grouping, self.codes, len(self.names))

    def moved_to(self, device: torch.device) -> "LabelColumn":
        """This column on device (a copy). Inputs: device.
        Output: LabelColumn. Side effects: none. Exceptions: none."""
        return LabelColumn(self.grouping, self.codes.to(device), self.names)


@dataclass(frozen=True, eq=False)
class GameScoringSet:
    """Everything one game is scored on.

    rows: the game's row roles.
    decks: its evaluation decks; None = no deck metric for this game.
    labels: its label columns (may be empty); groupings distinct.
    population: bool [n], the rows the label metrics, effective rank and
        mean cosine use.
    Derived once at construction (not constructor arguments):
    population_rows: int64, the population's row indexes.
    labelled_rows: per label column (same order), int64, the population's
        rows that column labels.
    scored_rows: int64, ascending and unique: every row a metric reads
        (the negative pool, the population, the deck members; labelled
        rows are inside the population). score_game reads embeddings
        only at these rows, so a consumer may embed only them.

    Inputs: none (data holder). Output: n/a. Side effects: none.
    Exceptions: ValueError if population is not bool, the parts disagree
        on the row count or the device, a deck member is outside the rows,
        a label column is not over the rows, or two label columns share a
        grouping.
    """

    rows: ScoringRows
    decks: ScoringDecks | None
    labels: tuple[LabelColumn, ...]
    population: torch.Tensor
    population_rows: torch.Tensor = dataclasses.field(init=False)
    labelled_rows: tuple[torch.Tensor, ...] = dataclasses.field(init=False)
    scored_rows: torch.Tensor = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        # Validate: every part in the rows' row space and on their device
        _require_same_row_space(self)

        # Derive the index lists every round would otherwise mask out
        object.__setattr__(self, "population_rows", _rows_of(self.population))
        labelled = tuple(
            _rows_of(self.population & (column.codes >= 0)) for column in self.labels
        )
        object.__setattr__(self, "labelled_rows", labelled)
        object.__setattr__(self, "scored_rows", _scored_rows_of(self))

    @property
    def game(self) -> GameId:
        """The rows' game. Inputs: none. Output: GameId. Side effects:
        none. Exceptions: none."""
        return self.rows.game

    @property
    def byte_count(self) -> int:
        """The bytes its tensors hold (what the set keeps on its device).

        Inputs: none. Output: int. Side effects: none. Exceptions: none.

        Example:
            >>> scoring_set.byte_count > 0
            True
        """
        tensors = [
            self.rows.negative_pool,
            self.rows.train_tier,
            self.rows.played,
            self.population,
            self.population_rows,
            *self.labelled_rows,
            self.scored_rows,
            *(column.codes for column in self.labels),
        ]
        if self.decks is not None:
            decks = self.decks
            tensors += [decks.offsets, decks.members, decks.padded, decks.member_decks]
        return sum(tensor.numel() * tensor.element_size() for tensor in tensors)

    def moved_to(self, device: torch.device) -> "GameScoringSet":
        """This set on device (copies, once). Inputs: device.
        Output: GameScoringSet. Side effects: host reads while deriving
        the index lists. Exceptions: none.

        Example:
            >>> scoring_set.moved_to(torch.device("cuda")).population.is_cuda
            True
        """
        decks = None if self.decks is None else self.decks.moved_to(device)
        return GameScoringSet(
            self.rows.moved_to(device),
            decks,
            tuple(column.moved_to(device) for column in self.labels),
            self.population.to(device),
        )


def _require_row_masks(key: RowSpaceKey, masks: dict[str, torch.Tensor]) -> None:
    """Private helper - single consumer is ScoringRows.__post_init__.

    Inputs: key (the row count; the game for the message), masks (name ->
        tensor). Output: none. Side effects: none.
    Exceptions: ValueError unless every mask is a bool [key.row_count]
        tensor and all are on one device.
    """
    devices = {mask.device for mask in masks.values()}
    for name, mask in masks.items():
        if mask.dtype != torch.bool or mask.shape != (key.row_count,):
            raise ValueError(
                f"{key.game.value} {name} must be bool [{key.row_count}], got "
                f"{mask.dtype} {tuple(mask.shape)}"
            )
    if len(devices) > 1:
        raise ValueError(
            f"{key.game.value} row masks are on several devices: {devices}"
        )


def _require_deck_csr(
    offsets: torch.Tensor, members: torch.Tensor, decks: int
) -> torch.Tensor:
    """Private helper - single consumer is ScoringDecks.__post_init__.

    Inputs: offsets, members, decks (len(deck_uuids)).
    Output: the deck sizes, int64 [g] on the CPU.
    Side effects: one host read of offsets.
    Exceptions: ValueError for decks == 0, offsets not int64 [decks + 1]
        starting at 0 with steps >= 2, members not int64 [offsets[-1]],
        or the two on different devices.
    """
    if decks < 1:
        raise ValueError("scoring decks need at least one deck")
    if offsets.dtype != torch.int64 or offsets.shape != (decks + 1,):
        raise ValueError(
            f"offsets must be int64 [{decks + 1}], got {offsets.dtype} "
            f"{tuple(offsets.shape)}"
        )
    if offsets.device != members.device:
        raise ValueError("offsets and members are on different devices")
    host_offsets = offsets.cpu()
    sizes = host_offsets[1:] - host_offsets[:-1]
    if int(host_offsets[0]) != 0 or int(sizes.min()) < 2:
        raise ValueError(
            "decks must start at offset 0 and hold at least 2 members each"
        )
    if members.dtype != torch.int64 or members.shape != (int(host_offsets[-1]),):
        raise ValueError(
            f"members must be int64 [{int(host_offsets[-1])}], got {members.dtype} "
            f"{tuple(members.shape)}"
        )
    return sizes


def _padded_view(
    members: torch.Tensor, sizes: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Private helper - single consumer is ScoringDecks.__post_init__.

    Inputs: members (int64 [m]), sizes (int64 [g], on the CPU, sum m).
    Output: (padded int64 [g, max size], -1 padded; member_decks int64
        [m]), both on members' device. Side effects: none.
    Exceptions: none.
    """
    device = members.device
    deck_count, widest = len(sizes), int(sizes.max())
    member_decks = torch.repeat_interleave(torch.arange(deck_count), sizes)
    starts = torch.cumsum(sizes, dim=0) - sizes
    positions = torch.arange(len(member_decks)) - starts[member_decks]
    padded = torch.full((deck_count, widest), -1, dtype=torch.int64)
    padded[member_decks, positions] = members.cpu()
    return padded.to(device), member_decks.to(device)


def _require_label_codes(grouping: str, codes: torch.Tensor, label_count: int) -> None:
    """Private helper - single consumer is LabelColumn.__post_init__.

    Inputs: grouping, codes, label_count (len(names)).
    Output: none. Side effects: one host read (min and max of codes).
    Exceptions: ValueError as LabelColumn's docstring.
    """
    if not grouping:
        raise ValueError("a label column needs a grouping")
    if codes.dtype != torch.int64 or codes.dim() != 1:
        raise ValueError(
            f"label {grouping!r} codes must be 1-D int64, got {codes.dtype} "
            f"{tuple(codes.shape)}"
        )
    if codes.numel() and (int(codes.min()) < -1 or int(codes.max()) >= label_count):
        raise ValueError(
            f"label {grouping!r} codes must be in [-1, {label_count}), got "
            f"[{int(codes.min())}, {int(codes.max())}]"
        )


def _require_same_row_space(scoring_set: GameScoringSet) -> None:
    """Private helper - single consumer is GameScoringSet.__post_init__.

    Inputs: scoring_set. Output: none. Side effects: host reads of the
        decks' largest member (once).
    Exceptions: ValueError as GameScoringSet's docstring.
    """
    rows = scoring_set.rows
    game, count, device = rows.game.value, rows.row_count, rows.negative_pool.device
    population = scoring_set.population
    if population.dtype != torch.bool or population.shape != (count,):
        raise ValueError(
            f"{game} population must be bool [{count}], got {population.dtype} "
            f"{tuple(population.shape)}"
        )
    tensors = [population]
    if scoring_set.decks is not None:
        members = scoring_set.decks.members
        if int(members.min()) < 0 or int(members.max()) >= count:
            raise ValueError(f"{game} deck members fall outside its {count} rows")
        tensors.append(members)
    groupings = [column.grouping for column in scoring_set.labels]
    if len(set(groupings)) != len(groupings):
        raise ValueError(f"{game} label groupings repeat: {groupings}")
    for column in scoring_set.labels:
        if column.codes.shape != (count,):
            raise ValueError(
                f"{game} label {column.grouping!r} has {column.codes.shape[0]} codes, "
                f"not one per row ({count})"
            )
        tensors.append(column.codes)
    if any(tensor.device != device for tensor in tensors):
        raise ValueError(f"{game} scoring set parts are on several devices")


def _scored_rows_of(scoring_set: "GameScoringSet") -> torch.Tensor:
    """Private helper - single consumer is GameScoringSet.__post_init__.
    The union of the negative pool, the population and the deck members.

    Inputs: scoring_set (its rows, population and decks validated).
    Output: int64, ascending and unique, on the set's device.
    Side effects: one host read (the count). Exceptions: none.
    """
    # A fresh tensor (|), so marking the deck members never writes the set's masks
    read = scoring_set.rows.negative_pool | scoring_set.population
    if scoring_set.decks is not None:
        read[scoring_set.decks.members] = True
    return _rows_of(read)


def _rows_of(mask: torch.Tensor) -> torch.Tensor:
    """Private helper - consumers are GameScoringSet.__post_init__ and
    _scored_rows_of.
    Inputs: mask (bool [n]). Output: int64 indexes of its True rows, on
    mask's device. Side effects: one host read (the count).
    Exceptions: none."""
    return mask.nonzero().flatten()

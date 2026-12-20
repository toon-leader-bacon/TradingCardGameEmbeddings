"""ChunkerKind: which chunker, as configs, snapshot paths and stamps name
it. Its own module so stamps can name a chunker without building one."""

from enum import StrEnum


class ChunkerKind(StrEnum):
    """Which chunker: its name in configs, snapshot paths and stamps."""

    FIELD = "field"
    WHOLE_CARD = "whole_card"
    TREE = "tree"

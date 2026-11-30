"""How card text is spelt: the one compact JSON form every encoder input
uses, for a whole card and for one field of it.

The feature cache is keyed by these exact bytes, so a change here
re-encodes every cached text, and must bump the version of every chunker
(chunkers.py) whose texts it changes. A field's text is exactly how that
key-value pair reads inside its card's text.
"""

import json
from typing import Any

from src.schema.card import GenericCard

# What every masking edit writes in place of a hidden value
MASK_TOKEN = "[MASK]"


def _compact_json(value: Any) -> str:
    """value as compact JSON: no spaces after "," or ":", non-ASCII kept
    as itself (an em dash, not \\u2014). Both cost fewer tokens than
    json.dumps' defaults and change nothing the encoder reads. Keys keep
    their order (never sorted: a mod may shuffle them on purpose).

    Private helper - consumers are serialize_card_to_json and field_text
    (the one definition of the compact form).
    Inputs: value (any JSON-serializable value).
    Output: str.
    Side effects: none.
    Exceptions: TypeError for a value json.dumps cannot serialize.
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def serialize_card_to_json(card: GenericCard) -> str:
    """The whole card's text: its raw_content as compact JSON.

    Inputs: card, any GenericCard from any onboarded game.
    Output: str, byte-identical to what this function returned when it
        lived in src/encoder_model/card_serialization.py.
    Side effects: none.
    Exceptions: TypeError for a non-JSON-serializable raw_content value.

    Example:
        >>> serialize_card_to_json(card)
        '{"name":"Lightning Bolt","mana_cost":"{R}","type_line":"Instant"}'
    """
    return _compact_json(card.raw_content)


def field_text(key: str, value: Any) -> str:
    """One field's text, `"key":value`, exactly as the pair reads inside
    serialize_card_to_json's output.

    Inputs: key, value (JSON-serializable).
    Output: str.
    Side effects: none.
    Exceptions: TypeError for a non-JSON-serializable value.

    Example:
        >>> field_text("cost", 3)
        '"cost":3'
    """
    return f"{_compact_json(key)}:{_compact_json(value)}"

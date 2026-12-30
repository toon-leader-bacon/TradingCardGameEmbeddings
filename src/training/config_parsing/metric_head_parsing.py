"""A resident run config's `metric_heads:` section -> MetricHeadCapacities
(dojos/resident/metric/head_capacity.py), and one capacity's
`{kind: ...}` mapping -> HeadCapacity (also a metric dojo's `head:` key).

    metric_heads:                       # optional; every key optional
      default: {kind: mlp, hidden: 256, depth: 1}   # today's heads
      class: {kind: linear}             # per readout family: regression,
      regression: {kind: mlp, hidden: 1024, depth: 2}   # class, distribution,
                                        # multi_label, masked_vector, options

A capacity is `{kind: linear}` (no other key) or `{kind: mlp, [hidden],
[depth]}` (hidden default 256, depth default 1: hidden layers).
"""

from typing import Callable

from src.dojos.resident.metric.head_capacity import (
    DEFAULT_CAPACITY,
    HeadCapacity,
    LinearCapacity,
    MetricHeadCapacities,
    MlpCapacity,
    ReadoutFamily,
)
from src.training.config_parsing.config_section import (
    ConfigSection,
    parse_by_kind,
)

# The capacity kinds' config names
_LINEAR = "linear"
_MLP = "mlp"
# The section's run-wide key (the others are ReadoutFamily values)
_DEFAULT_KEY = "default"


def parse_head_capacity(section: ConfigSection) -> HeadCapacity:
    """A `{kind: linear}` or `{kind: mlp, [hidden], [depth]}` mapping ->
    HeadCapacity.

    Inputs: section. Output: HeadCapacity. Side effects: marks keys read.
    Exceptions: ValueError naming the location: an unknown kind, an
        unknown key (hidden on a linear head), hidden or depth < 1.

    Example:
        >>> parse_head_capacity(ConfigSection({"kind": "linear"}, "head"))
        LinearCapacity()
    """
    return parse_by_kind(section, _CAPACITY_PARSERS)


def parse_metric_heads(section: ConfigSection) -> MetricHeadCapacities:
    """The `metric_heads:` section (module docstring) ->
    MetricHeadCapacities; an empty section is today's heads.

    Inputs: section (empty when the config has none).
    Output: MetricHeadCapacities. Side effects: marks keys read.
    Exceptions: ValueError naming the location: a key that is neither
        default nor a readout family (listing them), a bad capacity.

    Example:
        >>> heads = parse_metric_heads(
        ...     ConfigSection({"class": {"kind": "linear"}}, "config.metric_heads"))
        >>> heads.capacity_of(ReadoutFamily.CLASS)
        LinearCapacity()
    """
    by_family: dict[ReadoutFamily, HeadCapacity] = {}

    # The run-wide default, then each readout family's override
    default = DEFAULT_CAPACITY
    if section.has(_DEFAULT_KEY):
        default = parse_head_capacity(section.required_section(_DEFAULT_KEY))
    for family in ReadoutFamily:
        if section.has(family.value):
            capacity = parse_head_capacity(section.required_section(family.value))
            by_family[family] = capacity

    # Anything else is a typo of one of them
    _reject_unknown_families(section)
    return MetricHeadCapacities(default, by_family)


def _parse_linear(section: ConfigSection) -> LinearCapacity:
    """`{kind: linear}` -> LinearCapacity (parse_by_kind rejects other
    keys).

    Private helper - consumer is _CAPACITY_PARSERS.
    Inputs: section (kind already read; unused: a linear head has no
        keys of its own). Output: LinearCapacity.
    Side effects: none. Exceptions: none.
    """
    return LinearCapacity()


def _parse_mlp(section: ConfigSection) -> MlpCapacity:
    """`{kind: mlp, [hidden], [depth]}` -> MlpCapacity.

    Private helper - consumer is _CAPACITY_PARSERS.
    Inputs: section (kind already read). Output: MlpCapacity.
    Side effects: marks keys read. Exceptions: ValueError for a
        non-int or out-of-range value.
    """
    hidden = section.optional("hidden", int, MlpCapacity.hidden)
    depth = section.optional("depth", int, MlpCapacity.depth)
    return MlpCapacity(hidden, depth)  # parse_by_kind prefixes its errors


def _reject_unknown_families(section: ConfigSection) -> None:
    """Raise for a key of section that is neither default nor a readout
    family, naming the keys it may hold.

    Private helper - single caller is parse_metric_heads.
    Inputs: section (its known keys already read). Output: none.
    Side effects: none. Exceptions: ValueError naming the location.
    """
    known = {_DEFAULT_KEY} | {family.value for family in ReadoutFamily}
    unknown = [key for key in section.keys() if key not in known]
    if unknown:
        locations = [section.location_of(key) for key in unknown]
        raise ValueError(f"unknown metric head keys {locations}, want {sorted(known)}")


_CAPACITY_PARSERS: dict[str, Callable[[ConfigSection], HeadCapacity]] = {
    _LINEAR: _parse_linear,
    _MLP: _parse_mlp,
}

"""The resident run config's optional `staging:` section -> StagingSpec.

staging:                                # optional; these are the defaults
  policy: {kind: fixed}                 # or {kind: exhaustion_rotation, passes: 2,
                                        #   min_slice_examples: 1024,
                                        #   fill_with_slices: false}
  sweep:
    every_rounds: 1
    examples_per_dojo: null             # null: the whole VALIDATION tables
  stage_ahead: true                     # stage the expected next window ahead
"""

from typing import Callable

from src.training.config_parsing.config_section import (
    ConfigSection,
    construct_at,
    parse_by_kind,
)
from src.training.resident.staging_spec import (
    ExhaustionRotationSpec,
    FixedWindowSpec,
    StagingPolicySpec,
    StagingSpec,
    SweepSpec,
)


def parse_staging(section: ConfigSection) -> StagingSpec:
    """A `staging:` section (empty when absent) -> StagingSpec; each
    missing key takes its default.

    Inputs: section (top.optional_section("staging")).
    Output: StagingSpec. Side effects: marks keys read.
    Exceptions: ValueError naming the location for an unknown kind, an
        unread key or an out-of-range value.

    Example:
        >>> parse_staging(ConfigSection({"policy": {"kind": "fixed"}}, "staging"))
        StagingSpec(policy=FixedWindowSpec(), sweep=SweepSpec(...))
    """
    policy: StagingPolicySpec = FixedWindowSpec()
    if section.has("policy"):
        policy = parse_by_kind(section.required_section("policy"), _POLICY_PARSERS)
    sweep = _parse_sweep(section.optional_section("sweep"))
    stage_ahead = section.optional("stage_ahead", bool, StagingSpec.stage_ahead)
    section.reject_unread_keys()
    return StagingSpec(policy, sweep, stage_ahead)


def _parse_sweep(section: ConfigSection) -> SweepSpec:
    """`sweep:` -> SweepSpec: every_rounds (default 1), examples_per_dojo
    (an int, or null / absent for the whole tables).

    Private helper - single caller is parse_staging.
    Inputs: section. Output: SweepSpec. Side effects: marks keys read.
    Exceptions: ValueError for a wrong type, an unread key or an
        out-of-range value.
    """
    every_rounds = section.optional("every_rounds", int, 1)
    # null and an absent key both mean the whole tables
    examples_per_dojo = section.optional_or_none("examples_per_dojo", int)
    section.reject_unread_keys()
    return construct_at(
        section.where, lambda: SweepSpec(every_rounds, examples_per_dojo)
    )


def _parse_exhaustion_rotation(section: ConfigSection) -> ExhaustionRotationSpec:
    """`{kind: exhaustion_rotation, passes, min_slice_examples,
    fill_with_slices}` -> ExhaustionRotationSpec (each defaults as the
    spec's; an int passes is read as a float).

    Private helper - consumer is _POLICY_PARSERS.
    Inputs: section (kind read). Output: ExhaustionRotationSpec.
    Side effects: marks keys read.
    Exceptions: ValueError for an out-of-range value, named at section.
    """
    defaults = ExhaustionRotationSpec()
    passes = section.optional("passes", float, defaults.passes)
    min_slice_examples = section.optional(
        "min_slice_examples", int, defaults.min_slice_examples
    )
    fill_with_slices = section.optional(
        "fill_with_slices", bool, defaults.fill_with_slices
    )
    return construct_at(
        section.where,
        lambda: ExhaustionRotationSpec(passes, min_slice_examples, fill_with_slices),
    )


# Each policy kind's parser (parse_by_kind refuses unread keys)
_POLICY_PARSERS: dict[str, Callable[[ConfigSection], StagingPolicySpec]] = {
    "fixed": lambda section: FixedWindowSpec(),
    "exhaustion_rotation": _parse_exhaustion_rotation,
}

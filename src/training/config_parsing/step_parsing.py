"""The `step:` section of a resident run config -> StepSettings
(src/training/resident/step_spec.py has the shape and the defaults).

Strict, as the rest of the config: unknown and unread keys raise, every
error names its location.
"""

from src.training.config_parsing.config_section import ConfigSection, construct_at
from src.training.resident.step_spec import (
    ComposerSettings,
    DojoOrderSettings,
    ShareSettings,
    StepMode,
    StepSettings,
)

_DEFAULT_SHARES = ShareSettings()


def parse_step_settings(section: ConfigSection) -> StepSettings:
    """A `step:` section (empty when absent) -> StepSettings.

    Inputs: section. Output: StepSettings (one_dojo when empty).
    Side effects: marks keys read.
    Exceptions: ValueError naming the location for an unknown kind, a
        knob out of range, or an unknown key.

    Example:
        >>> parse_step_settings(top.optional_section("step")).composer
        DojoOrderSettings()
    """
    composer: ComposerSettings = DojoOrderSettings()
    if section.has("composer"):
        composer = _composer_of(section.required_section("composer"))
    mode = _mode_of(section)
    padded = section.optional("pad_head_banks", bool, False)
    section.reject_unread_keys()
    return StepSettings(composer, mode, padded)


def _mode_of(section: ConfigSection) -> StepMode:
    """The section's mode (eager when absent).

    Private helper - single caller is parse_step_settings.
    Inputs: section. Output: StepMode. Side effects: marks mode read.
    Exceptions: ValueError naming the location for another value.
    """
    value = section.optional("mode", str, StepMode.EAGER.value)
    try:
        return StepMode(value)
    except ValueError:
        raise ValueError(
            f"{section.location_of('mode')}: unknown mode {value!r} (eager or graph)"
        ) from None


def _composer_of(section: ConfigSection) -> ComposerSettings:
    """The `composer:` mapping -> its settings variant, by kind.

    Private helper - single caller is parse_step_settings.
    Inputs: section. Output: DojoOrderSettings or ShareSettings.
    Side effects: marks keys read.
    Exceptions: ValueError for an unknown kind, a bad knob or key.
    """
    kind = section.required("kind", str)
    result: ComposerSettings
    if kind == "one_dojo":
        result = DojoOrderSettings()
    elif kind == "reserved_shares":
        draws = section.optional("draws_per_step", int, _DEFAULT_SHARES.draws_per_step)
        limit = section.optional("serve_limit", int, _DEFAULT_SHARES.serve_limit)
        per_card = section.optional(
            "serve_per_card", int, _DEFAULT_SHARES.serve_per_card
        )
        slack = section.optional("lesson_slack", float, _DEFAULT_SHARES.lesson_slack)
        result = construct_at(
            section.where, lambda: ShareSettings(draws, limit, per_card, slack)
        )
    else:
        raise ValueError(
            f"{section.location_of('kind')}: unknown composer {kind!r} "
            "(one_dojo or reserved_shares)"
        )
    section.reject_unread_keys()
    return result

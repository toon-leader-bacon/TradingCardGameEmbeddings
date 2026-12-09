"""The longest slice that fits: a search over lengths whose fit is
monotone (a slice's bytes grow with its length), shared by the staging
policies (TRAIN slices) and the StageManager's sweeps (VALIDATION
cuts)."""

from typing import Callable


def longest_fitting_length(
    lowest: int, longest: int, fits: Callable[[int], bool]
) -> int | None:
    """The longest length in [lowest, longest] that fits, or None when
    lowest does not. longest is tried first (the common case: the whole
    range fits), then a binary search.

    Inputs: lowest (>= 1), longest (>= lowest), fits (monotone: true up
        to some length, false beyond).
    Output: int length or None.
    Side effects: calls fits (at most about log2(longest - lowest) + 2
        times).
    Exceptions: ValueError if lowest < 1 or longest < lowest.

    Example:
        >>> longest_fitting_length(1, 100, lambda length: length <= 37)
        37
    """
    if lowest < 1 or longest < lowest:
        raise ValueError(f"need 1 <= lowest <= longest, got {lowest} and {longest}")
    if fits(longest):
        return longest
    if not fits(lowest):
        return None

    # fits(low) holds and fits(high + 1) does not: narrow until they meet
    low, high = lowest, longest - 1
    while low < high:
        middle = (low + high + 1) // 2
        if fits(middle):
            low = middle
        else:
            high = middle - 1
    return low

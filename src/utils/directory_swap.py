"""Writing a directory whole: fill a staging directory beside it, then
swap it in, so a crash mid-write never leaves a half-written directory
under the final name. Used by the checkpointers and the dojos' table
store."""

import shutil
from pathlib import Path
from typing import Callable

# The staging directory beside the target: <directory name> + this
STAGING_SUFFIX = ".tmp"


def replace_directory(directory: Path, write: Callable[[Path], None]) -> None:
    """Write directory whole: write fills a staging directory beside it,
    which then replaces directory, so a crash mid-write never leaves a
    half-written directory under the final name.

    Inputs: directory, write (fills the directory it is given).
    Output: none.
    Side effects: creates, removes and renames directories (the staging
        directory is <directory>.tmp, STAGING_SUFFIX). A failure in
        write leaves directory as it was; a failure in the final swap
        (old directory removed, rename fails) loses it.
    Exceptions: whatever write raises; OSError.

    Example:
        >>> replace_directory(run / "latest", lambda staging: save(state, staging))
    """
    staging = directory.with_name(directory.name + STAGING_SUFFIX)
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    try:
        write(staging)
        shutil.rmtree(directory, ignore_errors=True)
        staging.rename(directory)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

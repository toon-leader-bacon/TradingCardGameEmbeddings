"""The chunk packages' one-way layering (src/utils/README.md):
chunk_inputs <- step_planning <- chunk_mods. A lower package never
imports a higher one, not even under TYPE_CHECKING."""

import ast
from pathlib import Path

import pytest

_UTILS = Path(__file__).parents[2] / "src" / "utils"

# package -> the chunk packages above it, which it must never import
_FORBIDDEN = {
    "chunk_inputs": ("step_planning", "chunk_mods"),
    "step_planning": ("chunk_mods",),
}


def _imported_modules(path: Path) -> set[str]:
    """Every module path.py imports, at any nesting. Relative imports
    are refused, so none can hide a higher package.

    Private helper - single consumer is the test below.
    Inputs: path. Output: dotted module names. Side effects: reads path.
    Exceptions: SyntaxError for unparsable source.
    """
    result: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name}: use absolute imports"
            result.add(node.module or "")
        elif isinstance(node, ast.Import):
            result.update(alias.name for alias in node.names)
    return result


@pytest.mark.parametrize("package", sorted(_FORBIDDEN))
def test_lower_package_never_imports_a_higher_one(package: str) -> None:
    offenders = [
        f"{path.name} imports {module}"
        for path in sorted((_UTILS / package).rglob("*.py"))
        for module in sorted(_imported_modules(path))
        for higher in _FORBIDDEN[package]
        if module.startswith(f"src.utils.{higher}")
    ]

    assert offenders == []

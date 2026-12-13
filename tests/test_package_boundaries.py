"""Enforce the core, environment, algorithm and task dependency directions."""

from __future__ import annotations

import ast
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
TASKS_ROOT = SRC_ROOT / "tasks"


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
    return names


def _offenders_in_tree(root: Path, forbidden: tuple[str, ...]) -> dict[str, list[str]]:
    hits: dict[str, list[str]] = {}
    for path in sorted(root.rglob("*.py")):
        bad = [
            module
            for module in sorted(_imported_modules(path))
            if any(module == name or module.startswith(f"{name}.") for name in forbidden)
        ]
        if bad:
            hits[str(path.relative_to(root))] = bad
    return hits


def test_mimicore_does_not_import_upper_layers() -> None:
    offenders = _offenders_in_tree(SRC_ROOT / "mimicore", ("mimic", "mimicenv", "tasks"))
    assert not offenders, f"mimicore must stay below all runtime and task layers: {offenders}"


def test_mimicenv_does_not_import_algorithm_or_task_layers() -> None:
    offenders = _offenders_in_tree(SRC_ROOT / "mimicenv", ("mimic", "tasks"))
    assert not offenders, f"mimicenv must stay independent of algorithms and tasks: {offenders}"


def test_mimic_does_not_import_environment_or_concrete_tasks() -> None:
    offenders = _offenders_in_tree(SRC_ROOT / "mimic", ("mimicenv", "tasks"))
    assert not offenders, f"mimic must compose plugins without static task imports: {offenders}"


def test_concrete_tasks_are_mutually_independent() -> None:
    task_names = sorted(
        path.name
        for path in TASKS_ROOT.iterdir()
        if path.is_dir() and (path / "__init__.py").is_file()
    )
    assert task_names, "no concrete task packages discovered"
    for task_name in task_names:
        forbidden = tuple(f"tasks.{name}" for name in task_names if name != task_name)
        if not forbidden:
            continue
        offenders = _offenders_in_tree(TASKS_ROOT / task_name, forbidden)
        assert not offenders, f"{task_name} must not import sibling tasks: {offenders}"


def test_velocity_is_discovered_and_isolated_from_tracking() -> None:
    """Velocity must be a discovered task package and statically independent of tracking."""
    task_names = {
        path.name
        for path in TASKS_ROOT.iterdir()
        if path.is_dir() and (path / "__init__.py").is_file()
    }
    assert {"tracking", "velocity"} <= task_names, f"missing task packages: {task_names}"
    offenders = _offenders_in_tree(TASKS_ROOT / "velocity", ("tasks.tracking",))
    assert not offenders, f"velocity must not statically import tracking: {offenders}"

"""Task-plugin contracts and entry-point discovery for the composition root."""

from __future__ import annotations

import importlib.metadata
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from mimic.config import AlgorithmPreset
    from mimic.rl.task_runtime import RuntimeBundle

_ENTRY_POINT_GROUP = "mixmimic.tasks"
_TASKS: dict[tuple[str, str], TaskPlugin] = {}
_LOADED = False


class TaskPlugin(Protocol):
    """The only concrete-task surface consumed by the generic framework."""

    task: str
    robot: str

    def register_components(self) -> None: ...

    def get_preset(self, name: str) -> AlgorithmPreset: ...

    def list_presets(self) -> list[str]: ...

    def deferred_flags(self, name: str) -> list[str]: ...

    def build_runtime(self, cfg: AlgorithmPreset, device: str) -> RuntimeBundle:
        """Assemble every task-side object the generic runner needs.

        The runner calls this once in ``__init__``; the returned bundle is the
        only channel through which the loop touches task-specific env / mdp /
        motion / reward math. Implementations must not leak concrete-task imports
        into ``mimic``.
        """
        ...


def register_task(plugin: TaskPlugin) -> None:
    """Register a task/robot composition; task packages call this at import."""
    _TASKS[(plugin.task, plugin.robot)] = plugin


def load_task_plugins() -> None:
    """Load installed task entry points once, without naming any task package."""
    global _LOADED
    if _LOADED:
        return
    entries = importlib.metadata.entry_points()
    selected = (
        entries.select(group=_ENTRY_POINT_GROUP) if hasattr(entries, "select") else entries.get(_ENTRY_POINT_GROUP, ())
    )
    for entry in selected:
        register_task(entry.load())
    _LOADED = True


def get_task(task: str, robot: str) -> TaskPlugin:
    """Resolve one concrete task/robot composition through the registry."""
    load_task_plugins()
    key = (task, robot)
    if key not in _TASKS:
        available = sorted(f"{name}/{entity}" for name, entity in _TASKS)
        raise KeyError(f"unknown task/robot {task!r}/{robot!r}; registered: {available}")
    return _TASKS[key]

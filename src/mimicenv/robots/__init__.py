"""Robot-entity registry, independent of algorithms and concrete tasks."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mimicenv.robot import RobotSpec

_REGISTRY: dict[str, Callable[[], RobotSpec]] = {}
_BUILTIN_PACKAGES = {"g1": "mimicenv.robots.g1"}


def register_robot(name: str, factory: Callable[[], RobotSpec]) -> None:
    """Register a factory returning a fresh immutable robot spec."""
    if not callable(factory):
        raise TypeError(f"register_robot({name!r}): factory must be callable, got {factory!r}")
    _REGISTRY[name] = factory


def get_robot(name: str) -> RobotSpec:
    """Resolve a robot entity without consulting any algorithm registry."""
    if name not in _REGISTRY and name in _BUILTIN_PACKAGES:
        importlib.import_module(_BUILTIN_PACKAGES[name])
    if name not in _REGISTRY:
        raise KeyError(f"unknown robot {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


def list_robots() -> list[str]:
    for module in _BUILTIN_PACKAGES.values():
        importlib.import_module(module)
    return sorted(_REGISTRY)

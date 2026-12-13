"""Task-agnostic algorithm-preset registry.

Concrete task packages own discovery and import their algorithm factories; this
module only stores factories and assembles fresh ``AlgorithmPreset`` instances.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mimic.config import AlgorithmPreset

_REGISTRY: dict[str, Callable[[], AlgorithmPreset]] = {}


def register_algo(name: str, factory: Callable[[], AlgorithmPreset]) -> None:
    """Register a zero-argument factory returning a fresh algorithm preset."""
    if not callable(factory):
        raise TypeError(f"register_algo({name!r}): factory must be callable, got {factory!r}")
    _REGISTRY[name] = factory


def assemble_algo(name: str) -> AlgorithmPreset:
    """Assemble a registered preset without importing any concrete task."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown algo {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]()


def list_algos() -> list[str]:
    """Return sorted names whose concrete factories have been registered."""
    return sorted(_REGISTRY)

"""Self-written lightweight algorithm-preset registry (Phase 8).

gym.register-style entry-point assembly WITHOUT the gymnasium dependency (the
MIXMIMIC src tree imports gymnasium zero times; Phase 7 rule: no new deps).

Design
------
Each algorithm directly expresses itself as an :class:`AlgorithmPreset` (see
``<algo>/preset.py``) and registers a single factory callable::

    register_algo("supermimic", supermimic.preset.make_preset)

``assemble_algo(name)`` lazily imports the algorithm subpackages (which trigger
``register_algo`` at import time, same pattern as the dynamics / gradient
registries in ``mimic.config``) and calls the factory, returning a **fresh**
preset each time. ``list_algos()`` returns the registered names.

Fail-loud (spec G6 / NFR-5): unknown names raise ``KeyError`` listing the
registered algos; no silent fallback.

NOTE: this module does NOT import the algorithm subpackages at top level — that
would create a cycle (registry -> algo -> registry). Registration is triggered
lazily inside :func:`_ensure_registered`.
"""
from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from mimic.config import AlgorithmPreset

# name -> factory callable returning a fresh AlgorithmPreset
_REGISTRY: dict[str, Callable[[], "AlgorithmPreset"]] = {}
_REGISTERED: bool = False

# Algorithm subpackages whose import triggers register_algo(...).
_ALGO_PACKAGES = ("supermimic", "instanttrack", "blinkmimic", "nablamimic", "shac")


def register_algo(name: str, factory: Callable[[], "AlgorithmPreset"]) -> None:
    """Register an algorithm's preset factory (idempotent overwrite).

    ``factory`` must be a zero-argument callable returning a fresh
    :class:`AlgorithmPreset` (callers mutate presets via ``with_overrides``, so
    each call must produce an independent instance).
    """
    if not callable(factory):
        raise TypeError(
            f"register_algo({name!r}): factory must be callable, got {factory!r}"
        )
    _REGISTRY[name] = factory


def _ensure_registered() -> None:
    """Import every algorithm subpackage so its register_algo(...) runs.

    Lazy (called inside assemble/list, never at module import) to avoid the
    registry -> algo -> registry cycle.
    """
    global _REGISTERED
    if _REGISTERED:
        return
    for pkg in _ALGO_PACKAGES:
        importlib.import_module(f"tasks.tracking.config.robots.g1.{pkg}")
    _REGISTERED = True


def assemble_algo(name: str) -> "AlgorithmPreset":
    """Return a fresh :class:`AlgorithmPreset` for ``name``.

    Calls the registered factory. Raises ``KeyError`` for unknown names
    (fail-loud, no silent fallback). Validation is left to the caller so a CLI
    override can still be layered via ``with_overrides`` before ``validate()``.
    """
    _ensure_registered()
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown algo {name!r}; registered: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[name]()


def list_algos() -> list[str]:
    """Return the sorted list of registered algorithm names."""
    _ensure_registered()
    return sorted(_REGISTRY)

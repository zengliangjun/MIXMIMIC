"""Extension registries (Phase 0): dynamics / gradients / runners.

Phase 0 populated ``RUNNERS``; Phase 3 fills ``DYNAMICS`` and ``GRADIENTS``
(learned_wm / toy, direct_bptt / perrow_clip_target). Lookups fail loudly
(KeyError) for unknown names (spec G6: no silent fallback).
"""

from __future__ import annotations

from typing import Any

DYNAMICS: dict[str, type] = {}
GRADIENTS: dict[str, type] = {}
RUNNERS: dict[str, type] = {}


def _register(table: dict[str, type], name: str):
    def deco(cls):
        if name in table:
            raise ValueError(f"registry already has {name!r}")
        table[name] = cls
        return cls
    return deco


def register_dynamics(name: str):
    return _register(DYNAMICS, name)


def register_gradient(name: str):
    return _register(GRADIENTS, name)


def register_runner(name: str):
    return _register(RUNNERS, name)


def get_runner(name: str) -> type:
    if name not in RUNNERS:
        raise KeyError(f"unknown runner backend {name!r}; registered: {sorted(RUNNERS)}")
    return RUNNERS[name]


def get_dynamics(name: str) -> type:
    if name not in DYNAMICS:
        raise KeyError(f"unknown dynamics {name!r}; registered: {sorted(DYNAMICS)}")
    return DYNAMICS[name]


def get_gradient(name: str) -> type:
    if name not in GRADIENTS:
        raise KeyError(f"unknown gradient {name!r}; registered: {sorted(GRADIENTS)}")
    return GRADIENTS[name]

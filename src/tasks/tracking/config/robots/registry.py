"""Tracking/G1 discovery adapter for the generic :mod:`mimic.presets` registry."""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import TYPE_CHECKING

from mimic.presets import assemble_algo as _assemble_algo
from mimic.presets import list_algos as _list_algos
from mimic.presets import register_algo as _register_algo

if TYPE_CHECKING:
    from mimic.config import AlgorithmPreset

_REGISTERED = False
_ALGO_PACKAGES = ("supermimic", "instanttrack", "blinkmimic", "nablamimic", "shac")


def register_algo(name: str, factory: Callable[[], AlgorithmPreset]) -> None:
    _register_algo(name, factory)


def _ensure_registered() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    for pkg in _ALGO_PACKAGES:
        importlib.import_module(f"tasks.tracking.config.robots.g1.{pkg}")
    _REGISTERED = True


def assemble_algo(name: str) -> AlgorithmPreset:
    _ensure_registered()
    return _assemble_algo(name)


def list_algos() -> list[str]:
    _ensure_registered()
    return _list_algos()

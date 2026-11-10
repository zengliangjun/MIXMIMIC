"""shac world-model config (Phase 9, config #3).

Inherits :class:`NablaMimicWMCfg` verbatim — shac shares NablaMimic's
``horizon=64`` (the frozen baseline fixture shows identical WM fields). So this
subclass adds no overrides; it exists to give shac a discoverable config class
and a landing spot for a future diff.
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.nablamimic.wm_cfg import NablaMimicWMCfg


@dataclass
class ShacWMCfg(NablaMimicWMCfg):
    """shac WM config = inherits NablaMimic (horizon=64, no further diff)."""

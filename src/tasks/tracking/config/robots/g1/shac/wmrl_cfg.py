"""shac WM-side training config (Phase 9, config #5).

Inherits :class:`NablaMimicWMRLCfg` (sharing ``iterations=400_000``), then
resets the action-target recipe fields that shac omits back to the SuperMimic
base defaults (the strict-subset rule, mirrored from blinkmimic ⊂ instanttrack):
``act_cot_clip=None``, ``at_steps=0``, ``at_delta=0.0``. A CLI override can
still re-enable them.
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.nablamimic.wmrl_cfg import NablaMimicWMRLCfg


@dataclass
class ShacWMRLCfg(NablaMimicWMRLCfg):
    """shac WMRL config (inherits iterations=400_000; no action-target recipe)."""

    act_cot_clip: float | None = None
    at_steps: int = 0
    at_delta: float = 0.0

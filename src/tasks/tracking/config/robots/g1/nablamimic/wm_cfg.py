"""NablaMimic world-model config (Phase 9, config #3).

Overrides the imagined-rollout ``horizon`` to 64 (vs. the SuperMimic baseline of
32), copied verbatim from the legacy ``_NABLAMIMIC_CORE`` preset. All other WM
fields stay at the base defaults (verified bit-exact by the frozen fixture).
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.base import BaseWMCfg


@dataclass
class NablaMimicWMCfg(BaseWMCfg):
    """NablaMimic WM config: horizon=64 (rest = base defaults)."""

    horizon: int = 64

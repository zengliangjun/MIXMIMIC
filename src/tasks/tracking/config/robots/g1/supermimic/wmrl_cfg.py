"""SuperMimic WM-side training config (Phase 8, config #5).

All defaults — SuperMimic is the bit-exact paper baseline, so this subclass
carries no overrides vs. :class:`BaseWMRLCfg` (lr=2e-4, wm_opt=adam, ...).
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.base import BaseWMRLCfg


@dataclass
class SuperMimicWMRLCfg(BaseWMRLCfg):
    """SuperMimic WMRL config = base defaults (paper baseline)."""

"""SuperMimic sim-side RL config (Phase 8, config #4).

All defaults — SuperMimic is the bit-exact paper baseline, so this subclass
carries no overrides vs. :class:`BaseEnvRLCfg`.
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.base import BaseEnvRLCfg


@dataclass
class SuperMimicEnvRLCfg(BaseEnvRLCfg):
    """SuperMimic EnvRL config = base defaults (paper baseline)."""

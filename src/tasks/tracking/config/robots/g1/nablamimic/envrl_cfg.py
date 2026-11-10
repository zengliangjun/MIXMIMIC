"""NablaMimic sim-side RL config (Phase 9, config #4).

Overrides ``action_noise`` to 0.05 (vs. the SuperMimic baseline of 0.1), copied
verbatim from the legacy ``_NABLAMIMIC_CORE`` preset. All other EnvRL fields stay
at the base defaults (verified bit-exact by the frozen fixture).
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.base import BaseEnvRLCfg


@dataclass
class NablaMimicEnvRLCfg(BaseEnvRLCfg):
    """NablaMimic EnvRL config: action_noise=0.05 (rest = base defaults)."""

    action_noise: float = 0.05

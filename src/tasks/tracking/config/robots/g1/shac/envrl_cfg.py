"""shac sim-side RL config (Phase 9, config #4).

Inherits :class:`NablaMimicEnvRLCfg` verbatim — shac shares NablaMimic's
``action_noise=0.05`` (the frozen baseline fixture shows identical EnvRL
fields). So this subclass adds no overrides.
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.nablamimic.envrl_cfg import NablaMimicEnvRLCfg


@dataclass
class ShacEnvRLCfg(NablaMimicEnvRLCfg):
    """shac EnvRL config = inherits NablaMimic (action_noise=0.05, no diff)."""

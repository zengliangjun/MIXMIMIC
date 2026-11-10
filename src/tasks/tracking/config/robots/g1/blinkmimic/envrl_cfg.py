"""blinkmimic sim-side RL config (Phase 8, config #4).

Inherits :class:`InstantTrackEnvRLCfg`, then resets the fields that
``scripts/presets.sh [main]`` omits vs. [instanttrack] back to the SuperMimic
base defaults (the strict-subset rule, presets.py L71-L79): ``static_compile``
/ ``overlap_*`` / ``batch_goal_enc`` off and ``pi_anneal_len`` zero. A CLI
override can still re-enable them.
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.instanttrack.envrl_cfg import (
    InstantTrackEnvRLCfg,
)


@dataclass
class BlinkMimicEnvRLCfg(InstantTrackEnvRLCfg):
    """blinkmimic EnvRL config (faithful subset of [instanttrack])."""

    static_compile: bool = False
    overlap_collect: bool = False
    overlap_wm: bool = False
    overlap_critic: bool = False
    pi_anneal_len: int = 0
    batch_goal_enc: bool = False

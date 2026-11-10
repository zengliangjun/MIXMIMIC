"""instantTrack sim-side RL config (Phase 8, config #4).

Overrides vs. :class:`BaseEnvRLCfg` copied verbatim from
``_INSTANTTRACK_CORE``: the cuda_graph backend (+ its fused_adam / no_sync hard
deps), the muon policy optimizer with 4x lr, the reward / reset toggles, the
perf-scheduling flags, and the pi-LR ramp. Only fields that differ from the
SuperMimic base default are listed (``lr_decay_len`` stays at the base default
300, which coincides with the source value, so it is not re-declared).
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.base import BaseEnvRLCfg


@dataclass
class InstantTrackEnvRLCfg(BaseEnvRLCfg):
    """instantTrack EnvRL config (faithful to scripts/presets.sh [instanttrack])."""

    backend: str = "cuda_graph"
    pi_opt: str = "muon"
    pi_batch: int = 2048
    pi_lr_mult: float = 4
    pi_ema: float = 0.995
    fail_reset: float = 0.3
    contact_reward: float = 0.25
    bin_fix: bool = True
    reset_masked: bool = True
    pi_ref_skip: bool = True
    ref_contact_fix: bool = True
    fused_adam: bool = True
    no_sync: bool = True
    fused_rot: bool = True
    compile_more: bool = True
    batch_goal_enc: bool = True
    collect_graph: bool = True
    graph_early: bool = True
    overlap_collect: bool = True
    overlap_wm: bool = True
    overlap_critic: bool = True
    static_compile: bool = True
    lr_decay_ret: float = 0.75
    lr_decay_by: int = 1400
    pi_anneal_len: int = 3000

"""shac sim-side RL config (Phase 9, config #4; Phase 10 deferred knobs).

Shares NablaMimic's ``action_noise=0.05`` (inherited). Because this class
subclasses :class:`NablaMimicEnvRLCfg`, it must explicitly override every Phase 10
faithful NablaMimic default back to the shac (base) values from
``configs/base/shac.args`` — otherwise it would inherit them.
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.nablamimic.envrl_cfg import NablaMimicEnvRLCfg


@dataclass
class ShacEnvRLCfg(NablaMimicEnvRLCfg):
    """shac EnvRL config = inherits NablaMimic's action_noise, overrides the rest."""

    # ---- Phase 10: shac defaults (configs/base/shac.args) ----
    critic_pre_state: bool = False
    term_penalty: tuple[float, float, float] | None = None
    reset_sampling: str = "uniform"
    uniform_over: str = "frames"
    pi_ref_skip: bool = False
    pi_ema: float = 0.0
    actor_ema_warmup: bool = False
    anchor_to_decoder: bool = False        # Phase 10 B2: shac omits --anchor-to-decoder
    enc_hoist: bool = False                # Phase 10 B2: shac omits --enc_hoist

"""NablaMimic sim-side RL config (Phase 9, config #4; Phase 10 deferred knobs).

Overrides ``action_noise`` to 0.05 (vs. the SuperMimic baseline of 0.1), copied
verbatim from the legacy ``_NABLAMIMIC_CORE`` preset. Phase 10 lands the faithful
NablaMimic ``configs/base/ours.args`` defaults for the deferred RL knobs; ``shac``
overrides every one of these back to the base defaults in its subclass.
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.base import BaseEnvRLCfg


@dataclass
class NablaMimicEnvRLCfg(BaseEnvRLCfg):
    """NablaMimic EnvRL config.

    action_noise=0.05 (Phase 9) plus the Phase 10 faithful defaults below.
    """

    action_noise: float = 0.05

    # ---- Phase 10: faithful NablaMimic defaults (configs/base/ours.args) ----
    critic_pre_state: bool = True          # critic fit on pre-transition (start) states
    term_penalty: tuple[float, float, float] | None = (2.0, 0.08, 0.10)  # (W, DZ0, DTILT0) train.termination_penalty
    reset_sampling: str = "supermimic"     # return-weighted 1 s-bin reset mix
    uniform_over: str = "bins"             # uniform reset part over 1 s bins
    pi_ref_skip: bool = True               # residual_action: a += (q_ref - q0) / alpha
    pi_ema: float = 0.999                  # --actor-ema (NablaMimic)
    actor_ema_warmup: bool = True          # --actor-ema-warmup: min(pi_ema, (1+n)/(10+n))
    anchor_to_decoder: bool = True         # Phase 10 B2: --anchor-to-decoder (faithful configs/base/ours.args)
    enc_hoist: bool = True                 # Phase 10 B2: --enc_hoist on (faithful ours.args)

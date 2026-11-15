"""NablaMimic algorithm: a direct :class:`AlgorithmPreset` expression.

Overrides copied verbatim from the legacy ``_NABLAMIMIC_CORE`` preset and the
Phase 10 faithful ``configs/base/ours.args`` defaults: a longer imagined
horizon (64), lower action noise (0.05), the action-target (PODS) recipe, the
Phase 10 RL knobs (critic on pre-transition states, termination penalty,
residual-action ref skip, actor EMA + warmup, anchor-to-decoder + encoder
hoist), a longer training horizon (400k iters), and the ``perrow_clip_target``
action-target gradient.

Only fields that differ from the SuperMimic component defaults are listed
(e.g. ``critic_pre_state`` / ``reset_sampling`` / ``uniform_over`` coincide
with the defaults and are not re-declared).
"""
from __future__ import annotations

from mimic.config import AlgorithmPreset
from tasks.tracking.config.env_cfg import make_default_env_cfg
from tasks.tracking.config.g1.spec import g1_spec


def make_preset() -> AlgorithmPreset:
    """Return a fresh NablaMimic preset."""
    env = make_default_env_cfg(spec=g1_spec())
    return AlgorithmPreset(
        # --- selection ---
        gradient="perrow_clip_target",
        # --- rollout ---
        horizon=64,
        # --- optimizer ---
        action_noise=0.05,
        # --- systems ---
        pi_ema=0.999,
        actor_ema_warmup=True,
        # --- env_reward ---
        term_penalty=(2.0, 0.08, 0.10),
        pi_ref_skip=True,
        anchor_to_decoder=True,
        enc_hoist=True,
        # --- update_loop ---
        iterations=400_000,
        # --- action_target ---
        act_cot_clip=3,
        at_steps=8,
        at_delta=0.03,
        at_lr=6e-4,
        at_delta_floor=0.3,
        # dual-source convergence (env_cfg authoritative)
        num_envs=env.scene.num_envs,
        goal_frames=env.commands.goal_frames,
        hist=env.observations.hist,
        # selection identity
        task="tracking",
        robot="g1",
        dynamics="learned_wm",
        env_cfg=env,
    )

"""Tracking task runtime assembly: builds the ``RuntimeBundle`` for the generic runner.

This is a verbatim move of the inline construction that used to live at the top of
``EagerRunner.__init__`` (``build_g1_runtime`` → ``apply_term_overrides`` → feet →
``Mirror`` → ``TrackingSim``). Keeping it task-side means the generic runner imports
no concrete task or simulator; tracking's numerics are assembled here and handed over
unchanged, guaranteeing bit-exact equivalence with the pre-refactor loop.
"""
from __future__ import annotations

from mimic.rl.nets import policy_ref_skip_cfg
from mimic.rl.task_runtime import RuntimeBundle
from mimicenv.env import TrackingSim
from mimicenv.mdp import rewards as R
from tasks.tracking.config.g1 import apply_term_overrides, build_g1_runtime
from tasks.tracking.mirror import Mirror
from tasks.tracking.rl.runners.reward_term import reward_term


def build_tracking_runtime(cfg, device) -> RuntimeBundle:
    """Assemble every task-side object the generic :class:`EagerRunner` consumes."""
    c = cfg
    # cfg.env_cfg (Phase 7) is the single source of truth for the env-side
    # components; None -> build_g1_runtime falls back to make_default_env_cfg()
    # (== pre-Phase-7 behavior byte-for-byte). c.hist is passed as the legacy
    # obs-history source (honored only when env_cfg is None; the typed
    # env_cfg.observations.hist wins otherwise).
    spec, kin, motion, layout, mdp, sim_cfg, terms = build_g1_runtime(
        device, motion_dir=c.logging.motion_dir, env_cfg=c.env_cfg, hist=c.rollout.hist)
    # Apply per-term reward/termination overrides before the env/nets read the term
    # set. Must land on both terms.cfg (sim path) and mdp.cfg (imagined path) so the
    # dual-state contract holds — apply_term_overrides enforces it.
    apply_term_overrides(terms, mdp, c.term_overrides)

    # feet for the contact reward (weight 0 by default; kept so mdp.reward matches the oracle)
    feet = [spec.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")] if spec.name == "g1" else []
    mdp.feet = feet

    # ---- mirror augmentation (Phase 1b-1): sample-time only, never written back to the buffer ----
    mirror = Mirror(spec, layout.slices, device) if c.systems.wm_mirror > 0 else None
    ref_skip = policy_ref_skip_cfg(spec) if c.env_reward.pi_ref_skip else None

    def make_env(num_envs, **kwargs):
        # **kwargs forwarded verbatim to TrackingSim → construction is byte-identical
        # to the pre-refactor inline calls: the main env passes the full cfg-derived
        # set (gamma / fail_reset / bin_fix / reset_masked / terms / ...); the eprobe
        # probe env passes only eval_mode / randomize / reset_noise / reset_sampling /
        # uniform_over, leaving the rest at TrackingSim's defaults.
        return TrackingSim(sim_cfg, num_envs, spec, motion, mdp, device, **kwargs)

    env = make_env(
        c.rollout.num_envs, gamma=c.optimizer.gamma, eval_mode=c.eval.play,
        fail_reset=c.env_reward.fail_reset, bin_fix=c.env_reward.bin_fix,
        reset_masked=c.env_reward.reset_masked,
        reset_sampling=c.env_reward.reset_sampling, uniform_over=c.env_reward.uniform_over,
        terms=terms)

    return RuntimeBundle(
        env=env,
        sim_cfg=sim_cfg,
        terms=terms,
        mdp=mdp,
        motion=motion,
        spec=spec,
        kin=kin,
        layout=layout,
        mirror=mirror,
        max_step_reward=float(R.MAX_STEP_REWARD),
        reward_term=reward_term,
        ref_skip_cfg=ref_skip,
        feet=feet,
        env_factory=make_env,
    )

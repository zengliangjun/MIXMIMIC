"""T4: per-preset typed reward overrides reach both reward paths via the runner.

AC-5: a preset carrying ``env_cfg.rewards.*`` (the typed, preferred path) must land
on BOTH ``mdp.cfg`` (imagined rollout) and ``terms.cfg`` (sim path) when a runner is
built — the same dual-state contract that the deprecated ``term_overrides`` alias
enforces. Bit-exactness of the default is guarded by ``test_scalar_alignment``.
"""
from __future__ import annotations

import pytest

from mimic.assemble import build_runner
from mimicore.motion import CONTROL_DT
from tasks.tracking.config.g1.env_cfg import TrackingEnvCfg
from tasks.tracking.mdp.rewards import RewardCfg

_TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=16, buffer_steps=128,
)


def test_env_cfg_rewards_reach_both_paths_via_runner():
    """TR-4.1: preset sets env_cfg.rewards.* -> both mdp.cfg and terms.cfg read it."""
    env = TrackingEnvCfg(rewards=RewardCfg(w_action_rate=-0.5, body_pos_std=0.4))
    runner = build_runner(preset_name="supermimic", backend="eager", device="cpu",
                          overrides={**_TINY, "env_cfg": env})
    # imagined path
    assert runner.mdp.cfg.w_action_rate == -0.5
    assert runner.mdp.cfg.body_pos_std == 0.4
    # sim path
    assert runner.terms.cfg.w_action_rate == -0.5
    assert runner.terms.cfg.body_pos_std == 0.4
    # sim-path aggregate weights reflect the typed override (CONTROL_DT folded in)
    assert runner.terms.reward_weights["action_rate"] == pytest.approx(-0.5 * CONTROL_DT)
    # term params close over the rebuilt cfg
    assert runner.terms.rewards["track"].params["cfg"] is runner.terms.cfg

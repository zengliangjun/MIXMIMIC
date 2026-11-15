"""shac algorithm: a direct :class:`AlgorithmPreset` expression.

shac is NablaMimic **without** the action-target recipe and the Phase 10
NablaMimic RL knobs: it shares NablaMimic's ``horizon=64``, ``action_noise=0.05``
and ``iterations=400_000``, but resets the deferred systems back to the
SuperMimic component defaults (``critic_pre_state=False``, ``reset_sampling=
"uniform"``, ``uniform_over="frames"``; the action-target fields and the other
Phase 10 toggles stay at their defaults). Its gradient is the registry default
``direct_bptt``.

Only fields that differ from the SuperMimic component defaults are listed.
"""
from __future__ import annotations

from mimic.config import AlgorithmPreset
from tasks.tracking.config.env_cfg import make_default_env_cfg
from tasks.tracking.config.g1.spec import g1_spec


def make_preset() -> AlgorithmPreset:
    """Return a fresh shac preset."""
    env = make_default_env_cfg(spec=g1_spec())
    return AlgorithmPreset(
        # --- rollout ---
        horizon=64,
        # --- optimizer ---
        action_noise=0.05,
        # --- critic ---
        critic_pre_state=False,
        # --- env_reward ---
        reset_sampling="uniform",
        uniform_over="frames",
        # --- update_loop ---
        iterations=400_000,
        # dual-source convergence (env_cfg authoritative)
        num_envs=env.scene.num_envs,
        goal_frames=env.commands.goal_frames,
        hist=env.observations.hist,
        # selection identity
        task="tracking",
        robot="g1",
        dynamics="learned_wm",
        gradient="direct_bptt",
        env_cfg=env,
    )

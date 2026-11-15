"""SuperMimic algorithm: a direct :class:`AlgorithmPreset` expression.

SuperMimic is the bit-exact paper baseline, so it carries **no** overrides vs.
the :class:`AlgorithmPreset` component defaults — only the default env config,
the dual-source convergence fields (read from the env object), and the selection
identity are set. Every other field keeps its component default.

The returned preset is a fresh instance (callers may mutate it via
``with_overrides`` without touching shared state).
"""
from __future__ import annotations

from mimic.config import AlgorithmPreset
from tasks.tracking.config.env_cfg import make_default_env_cfg
from tasks.tracking.config.g1.spec import g1_spec


def make_preset() -> AlgorithmPreset:
    """Return a fresh SuperMimic preset (= component defaults + default env)."""
    env = make_default_env_cfg(spec=g1_spec())
    return AlgorithmPreset(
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

"""S5 acceptance gate (feasible on CPU): public API surface coverage.

Asserts that every Layer-1 module is importable and that the cross-layer symbols the
stack relies on are reachable. Catches accidental removal / rename of public surface
during later phases. No env is constructed, so this is fast.
"""

from __future__ import annotations

import importlib.util


def _has(modname: str) -> bool:
    return importlib.util.find_spec(modname) is not None


def test_l1_modules_present():
    l1 = ["rotations", "dr", "sensing", "robot", "kinematics", "state",
          "motion", "buffer", "running_norm", "mdp_eval", "registry", "_version"]
    missing = [m for m in l1 if not _has(f"mimicore.{m}")]
    assert not missing, f"missing L1 modules: {missing}"


def test_key_symbols_reachable():
    import mimicore  # noqa: F401
    import tasks.tracking.rl.runners  # noqa: F401  (triggers EagerRunner registration)
    from mimicore.buffer import ReplayBuffer
    from mimicore.mdp_eval import aggregate_reward, eval_terms
    from mimicore.motion import BIN_FRAMES, CONTROL_DT, ReferenceMotion
    from mimicore.registry import RUNNERS, get_runner, register_runner
    from mimicore.rotations import mm3, mv3, so3_exp, so3_log, yaw_mat
    from mimicore.running_norm import RunningNorm
    from mimicore.state import flatten_state, invariant_features, inv_dim, obs_dim, obs_scale, state_dim, unflatten_state
    assert CONTROL_DT == 0.02
    assert "eager" in RUNNERS


def test_l2_l4_surfaces_reachable():
    # these imports pull in the (lazy) instantTrack dependency via conftest sys.path
    from mimicore.registry import get_runner
    from mimic.assemble import build_runner
    from mimic.config import AlgorithmPreset, validate
    from tasks.tracking.config.g1 import PRESETS, MotionCfg, build_g1_runtime, get_preset, g1_spec, list_presets
    from tasks.tracking.mdp import rewards as R
    from tasks.tracking.rl.env import TrackingSim
    from tasks.tracking.rl.nets import Critic, Policy, WorldModel
    from tasks.tracking.rl.objective import actor_objective
    from tasks.tracking.rl.runners.eager import EagerRunner
    from tasks.tracking.config.term_set import DECIMATION, PHYSICS_DT, TermSet, make_base_env_cfg, make_scene_cfg, make_sim
    assert R.MAX_STEP_REWARD == 0.1
    assert DECIMATION == 4
    assert "supermimic" in list_presets()  # migrated to the config registry (Phase 8)
    assert get_runner("eager") is EagerRunner

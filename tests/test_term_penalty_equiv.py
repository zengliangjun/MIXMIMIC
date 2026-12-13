"""Phase 10 T3 / AC-2: termination_penalty port + hazard_margins dual-state contract.

Pure-math items get a JAX fp64 reference (Q2 = 基准):
  * ``rewards.termination_penalty`` matches NablaMimic's formula within 1e-5.
  * ``None`` -> zero tensor (no-op path).
  * ``terminations.hazard_margins`` supplies the *identical* ``e_z`` / ``e_tilt``
    that ``bad_pose`` / ``soft`` threshold on (shared helper ``_height_tilt_errors``),
    so the penalty and termination math cannot drift apart.
Structural / wiring item:
  * ``EagerRunner._reward_term`` with ``term_penalty=None`` is byte-identical to the
    pre-Phase-10 path; with it set, the reward is exactly ``base + penalty`` and the
    soft-termination term is untouched (training-reward-only).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os

# jax picks its platform on first import; pin to cpu for a deterministic,
# device-independent reference (the math is identical on gpu too).
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import pytest
import torch
from instanttrack.g1.g1_constants import SPEC as REF_SPEC

import mimicenv.robot as new_robot
import mimicore.kinematics as new_kin
import mimicore.motion as new_motion
import mimicore.rotations as rot
from mimicenv.mdp import rewards as R
from mimicenv.mdp import terminations as T
from mimic.rl.runners.eager import EagerRunner as Runner
from tasks.tracking.rl.runners.reward_term import reward_term

_jax_ok = importlib.util.find_spec("jax") is not None
pytestmark = pytest.mark.skipif(not _jax_ok, reason="jax not installed (AC-2 reference)")

dev = "cuda" if torch.cuda.is_available() else "cpu"

assert_close = lambda x, y: torch.testing.assert_close(x, y, rtol=0.0, atol=0.0)  # noqa: E731

NEW_SPEC = new_robot.RobotSpec(
    **{f.name: getattr(REF_SPEC, f.name) for f in dataclasses.fields(REF_SPEC)}
)


def _jax_termination_penalty(dz, dtilt, w, dz0, dg0, term_height, term_tilt, dt):
    """NablaMimic train.termination_penalty, ported verbatim to jax (fp64 reference)."""
    import jax.numpy as jnp

    pen = ((jnp.maximum(dz - dz0, 0.0) / (term_height - dz0)) ** 2
           + (jnp.maximum(dtilt - dg0, 0.0) / (term_tilt - dg0)) ** 2)
    return -w * dt * pen


def _rand_state(B, J):
    q = torch.randn(B, 4, device=dev, dtype=torch.float32)
    q = q / q.norm(dim=-1, keepdim=True)
    Rm = rot.quat_to_mat(q)
    return (
        torch.randn(B, 3, device=dev), Rm, torch.randn(B, 3, device=dev),
        torch.randn(B, 3, device=dev), torch.randn(B, J, device=dev),
        torch.randn(B, J, device=dev),
    )


def _build_mdp():
    kin = new_kin.Kinematics(NEW_SPEC, dev)
    motion = new_motion.ReferenceMotion.from_dir(NEW_SPEC.motion_dir, NEW_SPEC, kin, dev)
    J = NEW_SPEC.num_joints
    default_q = torch.tensor(NEW_SPEC.default_joint_pos_list(), device=dev, dtype=torch.float32)
    xi_dim = 1 + J + 3
    from mimicenv.mdp.mdp import MDP as NewMDP

    mdp = NewMDP(kin, motion, default_q, xi_dim, cfg=R.RewardCfg())
    return mdp, kin, motion, J


# (W, dz0, dg0, term_height, term_tilt, dt) — includes NablaMimic source defaults
# [2, 0.08, 0.10] with term_height=0.25, term_tilt=0.8, dt=0.02.
_CONFIGS = [
    (2.0, 0.08, 0.10, 0.25, 0.8, 0.02),   # nablamimic defaults
    (1.0, 0.05, 0.05, 0.20, 0.7, 0.02),
    (5.0, 0.0, 0.0, 0.30, 0.9, 0.01),     # dz0/dg0 == 0 -> relu(e) directly
    (0.5, 0.10, 0.20, 0.25, 0.8, 0.02),
]

# (dz, dtilt) probe pairs covering: below both thresholds, above both, above only
# height, above only tilt, exactly at a threshold, and large errors.
_PROBES = [
    (0.0, 0.0),
    (0.02, 0.03),       # below dz0/dg0 for the default config -> zero
    (0.30, 0.85),       # above both for the default config
    (0.30, 0.03),       # above height only
    (0.02, 0.85),       # above tilt only
    (0.08, 0.10),       # exactly at dz0/dg0 -> relu(0) = 0
    (1.5, 1.5),         # large errors
]


@pytest.mark.parametrize("cfg_i", range(len(_CONFIGS)))
@pytest.mark.parametrize("probe_i", range(len(_PROBES)))
def test_termination_penalty_jax_parity(cfg_i, probe_i):
    """torch termination_penalty == jax reference (fp64 both), within 1e-5."""
    w, dz0, dg0, th, tt, dt = _CONFIGS[cfg_i]
    dz, dtilt = _PROBES[probe_i]

    # vectorize a little: batch of 5 with the same probe +/- small jitter so the
    # relu branch structure is exercised on real tensors (not just scalars).
    rng = np.random.default_rng(cfg_i * 100 + probe_i)
    dz_np = np.full(5, dz, dtype=np.float64) + rng.standard_normal(5) * 1e-6
    dtilt_np = np.full(5, dtilt, dtype=np.float64) + rng.standard_normal(5) * 1e-6

    e_z = torch.tensor(dz_np, dtype=torch.float64)
    e_tilt = torch.tensor(dtilt_np, dtype=torch.float64)
    torch_out = R.termination_penalty(e_z, e_tilt, (w, dz0, dg0), th, tt, dt=dt).numpy()

    import jax.numpy as jnp

    jax_out = np.asarray(
        _jax_termination_penalty(jnp.array(dz_np), jnp.array(dtilt_np),
                                 w, dz0, dg0, th, tt, dt)
    )
    max_abs = np.abs(torch_out - jax_out).max()
    assert max_abs <= 1e-5, (
        f"[cfg {cfg_i} probe {probe_i}] max abs diff {max_abs:.2e} > 1e-5"
    )


def test_termination_penalty_none_returns_zero():
    e_z = torch.randn(4, device=dev)
    e_tilt = torch.randn(4, device=dev)
    out = R.termination_penalty(e_z, e_tilt, None, 0.25, 0.8)
    assert out.shape == e_z.shape
    assert out.dtype == e_z.dtype
    assert out.device == e_z.device
    assert torch.equal(out, torch.zeros_like(e_z))


def test_termination_penalty_none_is_zero_on_cuda_too():
    if not torch.cuda.is_available():
        pytest.skip("cuda unavailable")
    e_z = torch.randn(4, device="cuda")
    e_tilt = torch.randn(4, device="cuda")
    out = R.termination_penalty(e_z, e_tilt, None, 0.25, 0.8)
    assert out.device.type == "cuda"
    assert torch.equal(out, torch.zeros_like(e_z))


def test_hazard_margins_matches_bad_pose_thresholds():
    """hazard_margins feeds bad_pose the identical e_z / e_tilt (dual-state contract).

    bad_pose(S) == (e_z > term_height) | (e_tilt > term_tilt) where (e_z, e_tilt)
    come from hazard_margins — proving the penalty and termination share one source
    of truth (the shared ``_height_tilt_errors`` helper).
    """
    _, _, motion, J = _build_mdp()
    from mimicenv.config.env_cfg import TerminationsCfg

    tcfg = TerminationsCfg()
    torch.manual_seed(11)
    B = 16
    S = _rand_state(B, J)
    f = torch.randint(0, motion.num_frames, (B,), device=dev)

    e_z, e_tilt = T.hazard_margins(S, motion, f)
    bad = T.bad_pose(S, motion, f, a=None, a_prev=None, xi=None, tcfg=tcfg)
    expected_bad = (e_z > tcfg.term_height) | (e_tilt > tcfg.term_tilt)
    assert_close(bad, expected_bad)

    # also reproduces the documented closed form directly from S / motion
    p, Rm = S[0], S[1]
    rp, rR = motion.root_p[f], motion.root_R[f]
    assert_close(e_z, (rp[..., 2] - p[..., 2]).abs())
    assert_close(e_tilt, (rR[..., 2, 2] - Rm[..., 2, 2]).abs())


def test_runner_reward_term_none_is_byte_identical():
    """With term_penalty=None (default), _reward_term returns exactly
    (mdp.reward, mdp.soft_termination) — byte-identical to pre-Phase-10."""
    from mimic.config import AlgorithmPreset

    mdp, _, motion, J = _build_mdp()
    torch.manual_seed(12)
    B = 8
    S = _rand_state(B, J)
    f = torch.randint(0, motion.num_frames, (B,), device=dev)
    a = torch.randn(B, J, device=dev)
    a_prev = torch.randn(B, J, device=dev)

    class _Stub:
        pass

    stub = _Stub()
    stub.mdp = mdp
    stub.cfg = AlgorithmPreset()  # term_penalty defaults to None
    stub.reward_term = reward_term  # injected by the task plugin (RuntimeBundle.reward_term)
    assert stub.cfg.term_penalty is None

    base_r = mdp.reward(S, f, a, a_prev, w_contact=stub.cfg.contact_reward)
    base_d = mdp.soft_termination(S, f)
    r, d = Runner._reward_term(stub, S, f, a, a_prev)
    assert_close(r, base_r)
    assert_close(d, base_d)


def test_runner_reward_term_adds_penalty_when_set():
    """With term_penalty set, reward == base + termination_penalty(hazard_margins),
    and soft-termination is unchanged (training-reward-only)."""
    from mimic.config import AlgorithmPreset

    mdp, _, motion, J = _build_mdp()
    torch.manual_seed(13)
    B = 8
    S = _rand_state(B, J)
    # guarantee a nonzero penalty: drive the root height / tilt far off reference.
    rp = motion.root_p[0]
    S[0][..., 2] = rp[..., 2] + 0.5          # +0.5 m height error >> dz0=0.08
    f = torch.zeros(B, device=dev, dtype=torch.long)
    a = torch.randn(B, J, device=dev)
    a_prev = torch.randn(B, J, device=dev)

    tp = (2.0, 0.08, 0.10)

    class _Stub:
        pass

    stub = _Stub()
    stub.mdp = mdp
    stub.cfg = AlgorithmPreset(term_penalty=tp)
    stub.reward_term = reward_term  # injected by the task plugin (RuntimeBundle.reward_term)

    base_r = mdp.reward(S, f, a, a_prev, w_contact=stub.cfg.contact_reward)
    base_d = mdp.soft_termination(S, f)
    r, d = Runner._reward_term(stub, S, f, a, a_prev)

    e_z, e_tilt = T.hazard_margins(S, motion, f)
    expected = base_r + R.termination_penalty(
        e_z, e_tilt, tp, mdp.tcfg.term_height, mdp.tcfg.term_tilt)
    assert_close(r, expected)
    assert_close(d, base_d)
    # the penalty must actually move the reward for this deliberately-bad state
    assert not torch.allclose(r, base_r)

"""Mirror augmentation contract (Phase 1b-1): involution + approximate aggregate reward symmetry.

The exact correctness gate is that Mirror is an involution: ``M(M(x)) == x`` for joints, state
and sim context. The reward is *approximately* symmetric at the aggregate level; individual terms
(e_body_ori / e_root_pos) are not, because the reference motion is not mirror-symmetric frame-by-frame
— this is expected and mirror augmentation remains valid because it targets the WM dynamics loss,
not the reward.
"""

from __future__ import annotations

import torch
import pytest

import mimicore.rotations as rot
from tasks.tracking.config.g1 import build_g1_runtime
from tasks.tracking.mirror import Mirror

dev = "cuda" if torch.cuda.is_available() else "cpu"

assert_close = lambda x, y: torch.testing.assert_close(x, y, rtol=0.0, atol=0.0)  # noqa: E731

_RT = None


def _rt():
    global _RT
    if _RT is None:
        _RT = build_g1_runtime(dev)
    return _RT


def _rand_state(B, J):
    q = torch.randn(B, 4, device=dev, dtype=torch.float32)
    q = q / q.norm(dim=-1, keepdim=True)
    R = rot.quat_to_mat(q)
    return (
        torch.randn(B, 3, device=dev), R, torch.randn(B, 3, device=dev),
        torch.randn(B, 3, device=dev), torch.randn(B, J, device=dev),
        torch.randn(B, J, device=dev),
    )


def test_mirror_is_involution():
    spec, kin, motion, layout, mdp, sim_cfg, terms = _rt()
    J = spec.num_joints
    mirror = Mirror(spec, layout.slices, dev)
    B = 64
    torch.manual_seed(0)

    # joints
    x = torch.randn(B, J, device=dev)
    assert_close(mirror.joints(mirror.joints(x)), x)

    # state (p, R, v, w, q, qd)
    S = _rand_state(B, J)
    S2 = mirror.state(mirror.state(S))
    for a, b in zip(S, S2):
        assert_close(a, b)

    # xi: joint_offset (perm+sign) and lateral COM offset (com[1]) flip; friction & com[0,2] stay
    xi = torch.randn(B, layout.dim, device=dev)
    assert_close(mirror.xi(mirror.xi(xi)), xi)


def test_mirror_reward_aggregate_approximately_preserved():
    spec, kin, motion, layout, mdp, sim_cfg, terms = _rt()
    J = spec.num_joints
    mirror = Mirror(spec, layout.slices, dev)
    B = 256
    torch.manual_seed(0)
    S = _rand_state(B, J)
    f = torch.randint(0, motion.num_frames, (B,), device=dev)
    a = torch.randn(B, J, device=dev)
    a_prev = torch.randn(B, J, device=dev)

    r = mdp.reward(S, f, a, a_prev, w_contact=0.0)
    Sm = mirror.state(S)
    rm = mdp.reward(Sm, f, mirror.joints(a), mirror.joints(a_prev), w_contact=0.0)

    # Empirically (g1, seed 0, B=256): mean abs diff ~2e-3, max ~1e-2 at the aggregate.
    # Term-level diffs (e_body_ori / e_root_pos) are large but weight-suppressed in the scalar reward.
    mad = float((r - rm).abs().mean())
    assert mad < 5e-2, f"aggregate reward not even approximately mirror-symmetric: mean abs diff {mad}"

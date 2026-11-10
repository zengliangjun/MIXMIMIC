"""State roundtrip and dimensional-consistency property tests for mimicore.state.

These complement ``test_l1_equiv.py`` (which pins bit-exact equivalence vs
instantTrack): here we check that the L1 state primitives are internally
consistent on their own (flatten <-> unflatten roundtrip, feature dims).
"""

from __future__ import annotations

import torch

import mimicore.rotations as rot
import mimicore.state as st

dev = "cuda" if torch.cuda.is_available() else "cpu"


def _rand_state(B, J):
    q = torch.randn(B, 4, device=dev, dtype=torch.float32)
    q = q / q.norm(dim=-1, keepdim=True)
    R = rot.quat_to_mat(q)
    return (
        torch.randn(B, 3, device=dev, dtype=torch.float32),
        R,
        torch.randn(B, 3, device=dev, dtype=torch.float32),
        torch.randn(B, 3, device=dev, dtype=torch.float32),
        torch.randn(B, J, device=dev, dtype=torch.float32),
        torch.randn(B, J, device=dev, dtype=torch.float32),
    )


def test_state_dim_consistency():
    for J in (1, 29):
        S = _rand_state(4, J)
        assert st.flatten_state(S).shape[-1] == st.state_dim(J)


def test_obs_scale_shape():
    for J in (1, 23, 29):
        assert st.obs_scale(J).shape == (st.obs_dim(J),)


def test_invariant_dim_consistency():
    for J in (1, 29):
        S = _rand_state(4, J)
        assert st.invariant_features(S).shape[-1] == st.inv_dim(J)


def test_flatten_unflatten_roundtrip():
    """p / v / w / q / qd survive roundtrip bit-exactly; R is reconstructed via
    quat so it is numerically close (not bit-exact) by design."""
    torch.manual_seed(0)
    J = 29
    S = _rand_state(8, J)
    x = st.flatten_state(S)
    p2, R2, v2, w2, q2, qd2 = st.unflatten_state(x)
    torch.testing.assert_close(p2, S[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(v2, S[2], rtol=0.0, atol=0.0)
    torch.testing.assert_close(w2, S[3], rtol=0.0, atol=0.0)
    torch.testing.assert_close(q2, S[4], rtol=0.0, atol=0.0)
    torch.testing.assert_close(qd2, S[5], rtol=0.0, atol=0.0)
    torch.testing.assert_close(R2, S[1], rtol=1e-5, atol=1e-5)

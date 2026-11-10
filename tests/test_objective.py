"""Phase 1b-2 (AC-6 / T11.2): actor_objective loop_cumprod path matches eager.

cuda_graph capture uses ``loop_cumprod=True`` (an explicit multiply loop) instead of
``torch.cumprod`` to keep the kernel capture-friendly. The two paths must agree to
fp32 rounding (verified max-abs diff ~3e-8; ``torch.cumprod``'s fused kernel rounds
slightly differently from the sequential loop).
"""

from __future__ import annotations

import torch

from tasks.tracking.rl.objective import actor_objective

# fp32 rounding tolerance: measured worst diff 2.98e-08, so 1e-6 is a safe 30x margin.
_TOL = 1e-6


def test_loop_cumprod_matches_eager_cumprod():
    torch.manual_seed(0)
    H, B = 32, 8
    r = torch.randn(H, B)
    d = torch.rand(H, B).clamp(0, 0.5)  # termination probs in [0, 0.5]
    v_boot = torch.randn(B)
    for gamma in (0.99, 1.0):
        J_e, ct_e, c_e = actor_objective(r, d, v_boot, gamma, loop_cumprod=False)
        J_l, ct_l, c_l = actor_objective(r, d, v_boot, gamma, loop_cumprod=True)
        assert torch.allclose(J_e, J_l, atol=_TOL, rtol=0)
        assert torch.allclose(ct_e, ct_l, atol=_TOL, rtol=0)
        assert torch.allclose(c_e, c_l, atol=_TOL, rtol=0)


def test_loop_cumprod_matches_eager_without_bootstrap():
    torch.manual_seed(1)
    H, B = 16, 4
    r = torch.randn(H, B)
    d = torch.rand(H, B).clamp(0, 0.3)
    J_e, ct_e, c_e = actor_objective(r, d, None, 0.99, loop_cumprod=False)
    J_l, ct_l, c_l = actor_objective(r, d, None, 0.99, loop_cumprod=True)
    assert torch.allclose(J_e, J_l, atol=_TOL, rtol=0)
    assert torch.allclose(ct_e, ct_l, atol=_TOL, rtol=0)
    assert torch.allclose(c_e, c_l, atol=_TOL, rtol=0)

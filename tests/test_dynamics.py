"""AC-2: the ``toy`` dynamics proves pluggability — runs the full closed loop
without touching the runner, keeps state shapes, and is differentiable; the
``learned_wm`` wrapper forwards ``step`` to the WorldModel unchanged.
"""

from __future__ import annotations

import math

import pytest
import torch

from mimic.assemble import build_runner
from tasks.tracking.dynamics.learned_wm import LearnedWorldModelDynamics
from tasks.tracking.dynamics.toy import ToyDynamics

# Mirrors tests/test_train_smoke.py::_TINY; iterations=2 so the closed loop
# exercises collect → wm_update → imag policy_update twice.
_TINY = dict(
    num_envs=4, iterations=2, wm_only_iters=0, log_every=1,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=16, buffer_steps=128,
)


# State 6-tuple layout S = (p, R, v, w, q, qd) per mimicore.state; q is index 4.
def _make_state(batch=2, nu=3):
    return (
        torch.randn(batch, 3),                # p
        torch.randn(batch, 3, 3),             # R
        torch.randn(batch, 3),                # v
        torch.randn(batch, 3),                # w
        torch.randn(batch, nu),               # q  <- ToyDynamics target
        torch.randn(batch, nu),               # qd
    )


def test_toy_step_preserves_shapes_and_is_differentiable():
    dyn = ToyDynamics()
    a = torch.randn(2, 3, requires_grad=True)
    S = _make_state(batch=2, nu=3)
    S1 = dyn.step(S, a, a_prev=None, xi_norm=None)
    assert isinstance(S1, tuple) and len(S1) == 6
    for s_in, s_out in zip(S, S1):
        assert s_out.shape == s_in.shape, "state shape must be preserved"
    # q gets 0.01 * a added; the gradient path a → q → scalar loss must be live.
    loss = S1[4].sum()
    loss.backward()
    assert a.grad is not None
    assert torch.isfinite(a.grad).all()
    assert (a.grad.abs() > 0).any(), "a.grad must flow through ToyDynamics.step"


def test_learned_wm_wrapper_forwards_step_to_wm():
    """The adapter must be a pure pass-through: same args in, wm.step's return
    out (AC-2 / F2.1). A stub WorldModel records the call so no real WM is built."""
    calls = {}

    class _StubWM:
        def step(self, S, a, a_prev, xi_norm):
            calls["args"] = (S, a, a_prev, xi_norm)
            return "wm_step_result"

    dyn = LearnedWorldModelDynamics(_StubWM())
    S = _make_state()
    a = torch.randn(2, 3)
    out = dyn.step(S, a, a_prev="ap", xi_norm="xn")
    assert out == "wm_step_result"
    assert calls["args"] == (S, a, "ap", "xn")


def test_toy_closed_loop_runs_two_iters_no_crash():
    """AC-2: build_runner(dynamics='toy') trains ≥2 iters, finite stats — the
    imagined rollout uses ToyDynamics while data collection still uses the real
    WM/sim, and nothing crashes."""
    runner = build_runner(preset_name="supermimic", backend="eager", device="cpu",
                          overrides={**_TINY, "dynamics": "toy"})
    assert isinstance(runner.dynamics, ToyDynamics)
    rc = runner.train()
    assert rc == 0, f"training loop exited with code {rc}"
    assert runner.sim_steps > 0
    assert math.isfinite(float(runner.wm.in_norm.mean.sum()))
    assert math.isfinite(float(runner.pi.obs_norm.mean.sum()))

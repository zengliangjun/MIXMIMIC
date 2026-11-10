"""AC-3: the runner consumes cfg.dynamics / cfg.gradient — switching either axis
actually dispatches to the registry-selected implementation (verified by spy /
call counting), not the old hardcoded paths.
"""

from __future__ import annotations

import pytest

from mimic.assemble import build_runner
from tasks.tracking.gradients.direct_bptt import DirectBPTT
from tasks.tracking.gradients.perrow_clip_target import PerRowClipThenTarget

_TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=16, buffer_steps=128,
)


def _collect_then_policy_update(runner):
    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    runner.collect(16, stats)
    runner.policy_update()


def test_imag_step_routes_to_dynamics_not_wm_step():
    """With dynamics='toy', the imagined rollout in policy_update must call
    ToyDynamics.step and must NOT call wm.step (F4.2)."""
    runner = build_runner(preset_name="supermimic", backend="eager", device="cpu",
                          overrides={**_TINY, "dynamics": "toy"})
    dyn_calls = {"n": 0}
    wm_calls = {"n": 0}
    real_dyn, real_wm = runner.dynamics.step, runner.wm.step
    runner.dynamics.step = lambda *a, **k: (dyn_calls.__setitem__("n", dyn_calls["n"] + 1), real_dyn(*a, **k))[1]
    runner.wm.step = lambda *a, **k: (wm_calls.__setitem__("n", wm_calls["n"] + 1), real_wm(*a, **k))[1]
    _collect_then_policy_update(runner)
    assert dyn_calls["n"] > 0, "imagined rollout never called dynamics.step"
    assert wm_calls["n"] == 0, f"imagined rollout must not call wm.step (got {wm_calls['n']})"


@pytest.mark.parametrize("grad_name, cls, extra", [
    ("direct_bptt", DirectBPTT, {}),
    ("perrow_clip_target", PerRowClipThenTarget,
     {"act_cot_clip": 3.0, "at_steps": 2, "at_delta": 0.03}),
])
def test_policy_update_delegates_to_selected_gradient_processor(grad_name, cls, extra):
    """F4.3: policy_update calls self.gradient.process exactly once, and the
    processor instance matches the gradient selected in the cfg."""
    runner = build_runner(preset_name="supermimic", backend="eager", device="cpu",
                          overrides={**_TINY, "gradient": grad_name, **extra})
    assert isinstance(runner.gradient, cls), type(runner.gradient)
    calls = {"n": 0}
    real = runner.gradient.process

    def spy(runner_, data):
        calls["n"] += 1
        return real(runner_, data)

    runner.gradient.process = spy
    _collect_then_policy_update(runner)
    assert calls["n"] == 1, f"{grad_name}: gradient.process called {calls['n']}× (expected 1)"

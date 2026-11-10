"""S4 smoke: the eager training loop runs end-to-end without crashing.

Exercises the full SuperMimic path on a tiny config (collect -> world-model fit ->
imagine BPTT policy update -> GAE critic fit) on the available device (CPU in the
agent sandbox), asserting a clean return code and finite running statistics. This is
the Phase 0 "最小训练闭环不崩 + 标量有限" acceptance gate; numeric alignment with
instantTrack at scale is S5.
"""

from __future__ import annotations

import math

import pytest
import torch

from mimic.assemble import build_runner
from mimicore.optim import MuonAdam


def test_eager_runner_one_iteration_no_crash():
    overrides = dict(
        num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
        pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=16, buffer_steps=128,
    )
    runner = build_runner(preset_name="supermimic", backend="eager", overrides=overrides)
    rc = runner.train()
    assert rc == 0, f"training loop exited with code {rc} (expected 0)"
    assert runner.sim_steps > 0, "no sim steps collected"
    # running statistics must stay finite after a full update cycle
    assert math.isfinite(float(runner.wm.in_norm.mean.sum()))
    assert math.isfinite(float(runner.wm.inc_norm.std().sum()))
    assert math.isfinite(float(runner.pi.obs_norm.mean.sum()))
    assert math.isfinite(float(runner.critic.norm.mean.sum()))


_TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=16, buffer_steps=128,
)


@pytest.mark.parametrize("extra", [
    {"wm_opt": "muon", "pi_opt": "muon"},
    {"wm_mirror": 0.5},
    {"wm_opt": "muon", "pi_opt": "muon", "wm_mirror": 0.5},
], ids=["muon", "mirror", "muon+mirror"])
def test_phase1b_muon_mirror_smoke(extra):
    """Phase 1b-1: muon + mirror run end-to-end without crashing; critic stays Adam."""
    overrides = dict(_TINY)
    overrides.update(extra)
    runner = build_runner(preset_name="instanttrack", backend="eager", overrides=overrides)
    if extra.get("wm_opt") == "muon":
        assert isinstance(runner.opt_wm, MuonAdam)
        assert isinstance(runner.opt_pi, MuonAdam)
    assert isinstance(runner.opt_v, torch.optim.Adam)  # critic never uses Muon
    # derive expectation from the *resolved* cfg (preset defaults apply), not the
    # raw overrides — instanttrack/blinkmimic default wm_mirror=0.5 since Phase 2.
    assert (runner.mirror is not None) == (runner.cfg.wm_mirror > 0)
    rc = runner.train()
    assert rc == 0, f"training loop exited with code {rc} (expected 0)"
    assert runner.sim_steps > 0

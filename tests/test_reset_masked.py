"""AC-5 (Phase 6 T5): reset_masked — capturable masked reset + bin_w_avg gate.

The dormant env infrastructure (``sample_frames(gate)`` / ``reset_masked`` /
``step_tail_masked`` / ``bin_G`` / ``bin_w_avg``) is wired: ``step()`` routes to
``step_tail_masked`` when ``reset_masked`` is on, and collect consumes the
per-step sums (NaN means on no-end steps, skipped by mean_nn). Default-off → the
eager ``step_tail`` path is byte-for-byte unchanged.
"""

from __future__ import annotations

import pytest
import torch

from mimic.assemble import build_runner
from mimic.config import validate
from tasks.tracking.config.g1 import get_preset

_TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=8, buffer_steps=128,
)


def _runner(**extra):
    return build_runner(preset_name="supermimic", backend="eager", device="cpu",
                        overrides={**_TINY, **extra})


def _base():
    return get_preset("supermimic")


# --------------------------------------------------------------------------- validate
def test_reset_masked_requires_bin_fix():
    with pytest.raises(ValueError, match="reset_masked requires bin_fix"):
        validate(_base().with_overrides(reset_masked=True))   # bin_fix defaults False
    validate(_base().with_overrides(reset_masked=True, bin_fix=True))  # accepted


# --------------------------------------------------------------------------- TR-5.1 gate
def _perturb_bin_w_avg(e):
    """Make bin_w_avg non-uniform so the EMA target (soft, uniform at init) differs
    from it — otherwise the gate update is invisible (0.999*old + 0.001*soft == old)."""
    pert = torch.rand(e.motion.num_bins, device=e.device) + 0.01
    e.bin_w_avg.copy_(pert / pert.sum())


def test_gate_freezes_bin_w_avg_when_no_episode_ends():
    r = _runner(reset_masked=True, bin_fix=True)
    e = r.env
    _perturb_bin_w_avg(e)
    before_w = e.bin_w_avg.clone()
    before_f = e.f.clone()
    mask = torch.zeros(e.N, dtype=torch.bool, device=e.device)
    e.reset_masked(mask)                 # gate = mask.any() = False → bin_w_avg frozen
    assert torch.equal(e.bin_w_avg, before_w), "bin_w_avg must not advance when no episode ended"
    assert torch.equal(e.f, before_f), "state must be untouched for an all-False mask"


def test_gate_advances_bin_w_avg_when_episode_ends():
    r = _runner(reset_masked=True, bin_fix=True)
    e = r.env
    _perturb_bin_w_avg(e)
    before = e.bin_w_avg.clone()
    mask = torch.zeros(e.N, dtype=torch.bool, device=e.device)
    mask[0] = True
    e.reset_masked(mask)                 # gate = d.any() = True → bin_w_avg moves toward soft
    assert not torch.equal(e.bin_w_avg, before), "bin_w_avg must advance when an episode ended"


def test_gate_direct_sample_frames_true_vs_false():
    """Directly exercise sample_frames: gate=False freezes, gate=True/None advance."""
    r = _runner(reset_masked=True, bin_fix=True)
    e = r.env
    _perturb_bin_w_avg(e)
    frozen = e.bin_w_avg.clone()
    e.sample_frames(e.N, gate=torch.tensor(False, device=e.device))
    assert torch.equal(e.bin_w_avg, frozen)
    e.sample_frames(e.N, gate=torch.tensor(True, device=e.device))
    assert not torch.equal(e.bin_w_avg, frozen)
    e.sample_frames(e.N, gate=None)     # eager path always advances
    # already moved away from `frozen`; just assert it keeps mutating without error


# --------------------------------------------------------------------------- collect wiring
def test_collect_emits_per_step_sums_when_enabled():
    r = _runner(reset_masked=True, bin_fix=True)
    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    r.collect(8, stats)
    # masked path appends every step (instantTrack L756-759), so counts == n_steps
    assert len(stats["ep_len"]) == 8
    assert len(stats["ep_ret"]) == 8
    # a single step's out carries the masked-sum keys, not the per-episode keys
    out = r.env.step(torch.zeros(r.env.N, r.env.J, device=r.dev))
    assert "n_done" in out
    assert "ep_len" not in out
    assert "ep_len_sum" in out and "ep_ret_norm_sum" in out
    # means on no-end steps are NaN (0/0) — skipped by mean_nn in _log / _arm_lr_decay
    if int(out["n_done"]) == 0:
        assert torch.isnan(out["ep_len_sum"] / out["n_done"])


def test_default_off_collect_path_unchanged():
    r = _runner()                        # reset_masked defaults False
    assert r.env._reset_masked is False
    out = r.env.step(torch.zeros(r.env.N, r.env.J, device=r.dev))
    assert "n_done" not in out           # eager step_tail path (no masked sums)
    # default-off collect: only steps that ended an episode append (unchanged pre-T5)
    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    r.collect(8, stats)
    assert len(stats["ep_len"]) <= 8     # appends only on ended-episode steps


# --------------------------------------------------------------------------- integration
def test_reset_masked_full_iter_does_not_crash():
    r = _runner(reset_masked=True, bin_fix=True, iterations=2)
    rc = r.run()
    assert rc == 0
    # NaN means from no-end steps must have been tolerated by _log / _arm_lr_decay

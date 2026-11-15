"""AC-4 (Phase 6 T4): progress-triggered policy-LR schedule.

Component-level checks of ``EagerRunner._pi_mult`` / ``_arm_lr_decay`` mirroring
instantTrack ``train.py`` L1057-1062 (multiplier math) and L1137-1141 (trigger).
The math is pure over ``cfg`` + ``decay_at``, so it is exercised on a lightweight
cfg holder (no env / net build) for determinism and speed; one real runner build
covers the checkpoint round-trip and the default-off bit-exact guard.
"""

from __future__ import annotations

import math

import pytest

from mimic.assemble import build_runner
from mimic.config import AlgorithmPreset
from tasks.tracking.rl.checkpoint import build_ckpt, load_into_runner
from tasks.tracking.rl.runners.eager import EagerRunner

_TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=16, buffer_steps=128,
)


class _CfgHolder:
    """Minimal stand-in for the parts of EagerRunner the schedule reads."""

    def __init__(self, **kw):
        self.cfg = AlgorithmPreset(**kw)
        self.decay_at = None


def _expected(it, decay_at, pi_lr_mult, lr_decay_len, pi_anneal_len, pi_anneal_min):
    """Independent re-implementation of instantTrack L1057-1062 (the oracle)."""
    if decay_at is None:
        return pi_lr_mult
    m = pi_lr_mult + (1.0 - pi_lr_mult) * min(1.0, (it - decay_at) / max(lr_decay_len, 1))
    if pi_anneal_len > 0 and it >= decay_at + lr_decay_len:
        u = min(1.0, (it - decay_at - lr_decay_len) / pi_anneal_len)
        m = pi_anneal_min + (1.0 - pi_anneal_min) * 0.5 * (1 + math.cos(math.pi * u))
    return m


# --------------------------------------------------------------------------- TR-4.1
@pytest.mark.parametrize("pi_lr_mult,lr_decay_len,pi_anneal_len,pi_anneal_min", [
    (4.0, 300, 3000, 0.1),
    (1.0, 100, 0, 0.1),     # no anneal: ramp to 1 then hold
    (2.0, 1, 50, 0.2),      # degenerate short windows
])
def test_pi_mult_matches_instanttrack_formula(pi_lr_mult, lr_decay_len, pi_anneal_len, pi_anneal_min):
    kw = dict(pi_lr_mult=pi_lr_mult, lr_decay_len=lr_decay_len,
              pi_anneal_len=pi_anneal_len, pi_anneal_min=pi_anneal_min)
    h = _CfgHolder(**kw)
    # before the trigger: constant
    for it in (0, 999):
        assert EagerRunner._pi_mult(h, it) == pi_lr_mult
    # arm and sweep a grid that spans ramp + anneal + hold
    decay_at = 1000
    h.decay_at = decay_at
    grid = [999, 1000, 1150, 1300, 1301, 2800, 4300, 5000]
    for it in grid:
        got = EagerRunner._pi_mult(h, it)
        exp = _expected(it, decay_at, pi_lr_mult, lr_decay_len, pi_anneal_len, pi_anneal_min)
        assert got == pytest.approx(exp), (it, got, exp)


def test_pi_mult_ramp_and_anneal_endpoints():
    """ramp reaches exactly 1; anneal reaches exactly pi_anneal_min and holds."""
    h = _CfgHolder(pi_lr_mult=4.0, lr_decay_len=300, pi_anneal_len=3000, pi_anneal_min=0.1)
    h.decay_at = 1000
    assert EagerRunner._pi_mult(h, 1300) == 1.0             # end of ramp
    assert EagerRunner._pi_mult(h, 4300) == pytest.approx(0.1)  # end of anneal
    assert EagerRunner._pi_mult(h, 9999) == pytest.approx(0.1)  # holds after anneal


def test_arm_lr_decay_triggers_on_return():
    h = _CfgHolder(lr_decay_ret=0.75, lr_decay_by=0, pi_lr_mult=4.0, lr_decay_len=300)
    stats = {"ep_ret": [0.5]}                       # below threshold
    EagerRunner._arm_lr_decay(h, it=9, stats=stats)
    assert h.decay_at is None
    stats = {"ep_ret": [0.8]}                       # at/above threshold
    EagerRunner._arm_lr_decay(h, it=9, stats=stats)
    assert h.decay_at == 10                         # it + 1 (mirrors instantTrack L1139)


def test_arm_lr_decay_no_rearm_after_trigger():
    h = _CfgHolder(lr_decay_ret=0.75, lr_decay_by=0, pi_lr_mult=4.0, lr_decay_len=300)
    EagerRunner._arm_lr_decay(h, it=9, stats={"ep_ret": [0.8]})
    assert h.decay_at == 10
    EagerRunner._arm_lr_decay(h, it=20, stats={"ep_ret": [0.95]})  # higher still
    assert h.decay_at == 10                         # never moves once armed


def test_arm_lr_decay_deadline_forces_trigger():
    h = _CfgHolder(lr_decay_ret=0.75, lr_decay_by=100, pi_lr_mult=4.0, lr_decay_len=300)
    EagerRunner._arm_lr_decay(h, it=98, stats={"ep_ret": [0.1]})   # below threshold, before deadline
    assert h.decay_at is None
    EagerRunner._arm_lr_decay(h, it=99, stats={"ep_ret": [0.1]})   # it+1 == 100 == deadline
    assert h.decay_at == 100


def test_arm_lr_decay_skips_nan_and_is_off_by_default():
    # NaN entries (--reset_masked, no episode end) are excluded from the mean,
    # matching the reference's mean_nn; a lone NaN window must not spuriously arm.
    h = _CfgHolder(lr_decay_ret=0.75, lr_decay_by=0, pi_lr_mult=4.0, lr_decay_len=300)
    EagerRunner._arm_lr_decay(h, it=9, stats={"ep_ret": [float("nan"), 0.8]})
    assert h.decay_at == 10                         # mean of the non-NaN = 0.8 arms
    h2 = _CfgHolder(lr_decay_ret=0.75)              # lr_decay_by=0
    EagerRunner._arm_lr_decay(h2, it=9, stats={"ep_ret": [float("nan")]})  # all-NaN window → mean 0
    assert h2.decay_at is None
    # default: lr_decay_ret == 0 → never arms regardless of return
    h3 = _CfgHolder()
    EagerRunner._arm_lr_decay(h3, it=9, stats={"ep_ret": [100.0]})
    assert h3.decay_at is None


# --------------------------------------------------------------------------- TR-4.2
def test_default_off_pi_mult_is_constant_and_lr_at_unchanged():
    """All schedule fields at defaults → bit-exact identical to pre-Phase-6."""
    h = _CfgHolder()
    assert h.cfg.lr_decay_ret == 0.0
    assert h.cfg.pi_anneal_len == 0
    assert h.decay_at is None
    base = h.cfg.pi_lr_mult
    for it in range(0, 3000, 7):
        assert EagerRunner._pi_mult(h, it) == base          # constant multiplier
    # lr_at is untouched (cosine base) — sanity-check a few known values.
    for it in (0, 1, 125000, 250000):
        lr = EagerRunner.lr_at(h, it)
        assert lr == h.cfg.lr * (0.03 if it >= h.cfg.lr_decay_iters else
                                  (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / h.cfg.lr_decay_iters))))


def test_real_runner_default_off_and_ckpt_roundtrip(tmp_path):
    """One real runner: default decay_at is None; checkpoint persists/restores it;
    an old checkpoint lacking the field loads as None (backward compat)."""
    runner = build_runner(preset_name="supermimic", backend="eager", device="cpu",
                          overrides={**_TINY})
    assert runner.decay_at is None                       # default off
    assert runner._pi_mult(0) == runner.cfg.pi_lr_mult   # bit-exact constant
    # arm it, save, restore into the same runner after clearing
    runner.decay_at = 42
    ck = build_ckpt(runner, full=True, it=10)
    assert ck["decay_at"] == 42
    runner.decay_at = None
    load_into_runner(runner, ck)
    assert runner.decay_at == 42
    # old checkpoint (no decay_at key) → None, no error
    del ck["decay_at"]
    runner.decay_at = 7
    load_into_runner(runner, ck)
    assert runner.decay_at is None

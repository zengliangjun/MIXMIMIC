"""Phase 6 T1 (AC-1): policy EMA (pi_ema) — validation, decay math, checkpoint I/O.

Faithful to instantTrack ``train.py``:
- collect / train use the LIVE ``pi``; ``pi_avg`` is the Polyak average saved as
  checkpoint ``"pi"`` (what eval / play loads) and resumed from ``"pi_avg"``;
- ``pi_ema==0`` → ``pi_avg is None`` → behavior bit-exact identical to pre-Phase-6.

Component-level + checkpoint-level tests on eager/CPU (deterministic, no full
training curve). Uses ``build_runner`` so the real EagerRunner wiring is exercised.
"""

from __future__ import annotations

import copy

import pytest
import torch

from mimic.assemble import build_runner
from mimic.config import validate
from tasks.tracking.config.g1 import get_preset
from tasks.tracking.rl.checkpoint import (
    build_ckpt,
    load_into_runner,
)

DEV = "cpu"
TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=100,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=8, buffer_steps=64,
)


def _make_runner(pi_ema: float):
    ov = dict(TINY)
    ov["pi_ema"] = pi_ema
    return build_runner(preset_name="supermimic", backend="eager", device=DEV, overrides=ov)


def _first_param(module):
    return next(module.parameters())


# ------------------------------------------------------------------ TR-1.1
def test_validate_accepts_pi_ema_positive():
    # validate() no longer rejects pi_ema > 0 (Phase 6 T1); both presets accept it.
    validate(get_preset("supermimic").with_overrides(pi_ema=0.995))
    validate(get_preset("instanttrack").with_overrides(pi_ema=0.995))
    validate(get_preset("blinkmimic").with_overrides(pi_ema=0.995))


def test_pi_ema_defaults_by_preset():
    # supermimic = no flags → pi_ema stays 0 (off). Phase 6 (T8): the source
    # presets turn pi_ema on (0.995, faithful to scripts/presets.sh).
    assert get_preset("supermimic").pi_ema == 0.0
    assert get_preset("instanttrack").pi_ema == 0.995
    assert get_preset("blinkmimic").pi_ema == 0.995


# ------------------------------------------------------------------ TR-1.2
def test_ema_decay_math_matches_lerp():
    """After a no-op first step (avg == live initially), mutating the live policy
    and stepping produces avg = pi_ema*avg + (1-pi_ema)*live (foreach_lerp)."""
    decay = 0.5
    r = _make_runner(pi_ema=decay)
    assert r.pi_avg is not None
    # initially avg is a deepcopy of live → equal
    assert torch.equal(_first_param(r.pi_avg.module), _first_param(r.pi))
    assert int(r.pi_avg.n_averaged) == 0

    r._ema_step()  # first step: lerp(avg==live, live, t) → no-op
    assert torch.equal(_first_param(r.pi_avg.module), _first_param(r.pi))
    assert int(r.pi_avg.n_averaged) == 1

    live_p = _first_param(r.pi)
    avg_p = _first_param(r.pi_avg.module)
    prev_avg = avg_p.detach().clone()
    with torch.no_grad():
        live_p.add_(3.0)  # move the live policy away from the average
    r._ema_step()
    expected = decay * prev_avg + (1.0 - decay) * live_p.detach()
    assert torch.allclose(avg_p, expected), "EMA step did not follow pi_ema*avg + (1-pi_ema)*live"
    assert int(r.pi_avg.n_averaged) == 2
    # average must have diverged from the (now-mutated) live policy
    assert not torch.equal(avg_p, live_p)


def test_pi_ema_zero_is_none_and_bit_exact():
    """pi_ema==0 → no AveragedModel, no EMA math, checkpoint pi == pi_live."""
    r = _make_runner(pi_ema=0.0)
    assert r.pi_avg is None
    r._ema_step()  # must be a safe no-op
    ck = build_ckpt(r, full=True, it=0)
    assert ck["pi_avg"] is None
    assert set(ck["pi"]) == set(ck["pi_live"])
    for k in ck["pi"]:
        assert torch.equal(ck["pi"][k], ck["pi_live"][k])


# ------------------------------------------------------------------ TR-1.3
def test_checkpoint_stores_pi_avg_and_pi_live():
    decay = 0.5
    r1 = _make_runner(pi_ema=decay)
    # diverge avg from live deterministically (no full training needed)
    live_p = _first_param(r1.pi)
    with torch.no_grad():
        live_p.add_(2.0)
    r1._ema_step()
    with torch.no_grad():
        live_p.add_(2.0)
    r1._ema_step()

    ck = build_ckpt(r1, full=True, it=7, wall_time=1.23)
    # full ckpt carries the avg + live + full AveragedModel state
    assert ck["pi_avg"] is not None
    assert ck["iteration"] == 7
    assert ck["pi_live"] is not None
    # "pi" == averaged policy (what eval loads); "pi_live" == live; they differ
    for k in r1.pi_avg.module.state_dict():
        assert torch.equal(ck["pi"][k], r1.pi_avg.module.state_dict()[k])
    assert not torch.equal(ck["pi"][next(iter(ck["pi"]))], ck["pi_live"][next(iter(ck["pi_live"]))])
    # light/eval ckpt omits the avg state (ref-compatible)
    light = build_ckpt(r1, full=False, it=7)
    assert light["pi_avg"] is None
    assert light["pi"] is not None and light["pi_live"] is not None


def test_checkpoint_resume_restores_live_and_avg(tmp_path):
    decay = 0.5
    r1 = _make_runner(pi_ema=decay)
    live_p = _first_param(r1.pi)
    with torch.no_grad():
        live_p.add_(2.0)
    r1._ema_step()
    ck = build_ckpt(r1, full=True, it=3, wall_time=0.5)

    r2 = _make_runner(pi_ema=decay)  # fresh runner, pi_ema on → pi_avg exists
    it, sim, wall = load_into_runner(r2, ck, map_location=DEV)
    assert it == 3 and wall == 0.5
    # live policy restored from "pi_live" (not the average)
    for k in r1.pi.state_dict():
        assert torch.equal(r2.pi.state_dict()[k], r1.pi.state_dict()[k]), (k, "live")
    # averaged model restored from "pi_avg"
    sd1, sd2 = r1.pi_avg.state_dict(), r2.pi_avg.state_dict()
    assert set(sd1) == set(sd2)
    for k in sd1:
        assert torch.equal(sd1[k].cpu(), sd2[k].cpu()), (k, "avg")
    assert int(r2.pi_avg.n_averaged) == int(r1.pi_avg.n_averaged)


def test_checkpoint_without_pi_avg_loads_via_fallback(tmp_path):
    """A pre-Phase-6 checkpoint (no 'pi_avg' key) must still load: the EMA is
    continued from the saved averaged 'pi' with n_averaged=1 (instantTrack L260)."""
    decay = 0.5
    r1 = _make_runner(pi_ema=decay)
    live_p = _first_param(r1.pi)
    with torch.no_grad():
        live_p.add_(5.0)
    r1._ema_step()
    ck = build_ckpt(r1, full=True, it=2)
    old_ck = {k: v for k, v in ck.items() if k != "pi_avg"}  # simulate old ckpt

    r2 = _make_runner(pi_ema=decay)
    # must not raise
    load_into_runner(r2, old_ck, map_location=DEV)
    # live policy came from "pi_live"; avg initialized from "pi" (= saved average)
    for k in r1.pi.state_dict():
        assert torch.equal(r2.pi.state_dict()[k], r1.pi.state_dict()[k]), (k, "live")
    for k in r1.pi_avg.module.state_dict():
        assert torch.equal(r2.pi_avg.module.state_dict()[k], r1.pi_avg.module.state_dict()[k]), (k, "avg")
    assert int(r2.pi_avg.n_averaged) == 1

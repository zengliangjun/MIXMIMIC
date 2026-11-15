"""Phase 10 T6 / AC-5: actor_ema_warmup schedule (NablaMimic train.py L840).

The EMA retention on the running average becomes ``min(pi_ema, (1+n)/(10+n))``
when ``actor_ema_warmup`` is on (a short warmup that weights the live policy
heavily in the first updates), else stays exactly ``pi_ema``. The lerp weight on
the live policy is ``1 - retention``.

  * TR-6.1: pure helper ``_ema_lerp_weight`` matches the formula for several n,
    warmup on/off; and a real ``_ema_step`` applies the warmup-capped weight.
  * TR-6.3: ``pi_ema == 0`` → ``pi_avg is None`` → ``_ema_step`` is a safe no-op
    (unchanged-algo behavior preserved).
"""

from __future__ import annotations

import torch

from mimic.assemble import build_runner
from tasks.tracking.rl.runners.eager import EagerRunner as Runner

DEV = "cpu"
TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=100,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=8, buffer_steps=64,
)


def _make_runner(**overrides):
    ov = dict(TINY)
    ov.update(overrides)
    return build_runner(preset_name="supermimic", backend="eager", device=DEV, overrides=ov)


def _first_param(module):
    return next(module.parameters())


def _retention(pi_ema, warmup, n):
    return min(pi_ema, (1.0 + n) / (10.0 + n)) if warmup else pi_ema


# ------------------------------------------------------------------ TR-6.1 pure
def test_ema_lerp_weight_warmup_off_is_exactly_one_minus_pi_ema():
    for pi_ema in (0.0, 0.5, 0.9, 0.999):
        for n in (0, 1, 5, 10, 100):
            assert Runner._ema_lerp_weight(pi_ema, False, n) == 1.0 - pi_ema


def test_ema_lerp_weight_warmup_on_matches_formula():
    pi_ema = 0.999
    for n in (0, 1, 2, 5, 9, 10, 99, 1000, 1_000_000):
        w = Runner._ema_lerp_weight(pi_ema, True, n)
        ret = _retention(pi_ema, True, n)
        assert abs(w - (1.0 - ret)) < 1e-12
        # warmup caps retention at/below pi_ema → live weight is >= the cold weight
        assert ret <= pi_ema + 1e-12
        assert w >= 1.0 - pi_ema - 1e-12
    # very large n → retention approaches pi_ema from below (warmup essentially off)
    assert abs(Runner._ema_lerp_weight(pi_ema, True, 10_000_000) - (1.0 - pi_ema)) < 1e-6


def test_ema_lerp_weight_warmup_small_pi_ema_picks_pi_ema_for_large_n():
    pi_ema = 0.3
    # n=0: (1+0)/(10+0) = 0.1 < 0.3 → min=0.1 → live weight 0.9
    assert Runner._ema_lerp_weight(pi_ema, True, 0) == 1.0 - 0.1
    # large n: (1+n)/(10+n) > 0.3 → min=pi_ema → live weight 1-pi_ema
    assert Runner._ema_lerp_weight(pi_ema, True, 1000) == 1.0 - pi_ema


# ------------------------------------------------------------ TR-6.1 end-to-end
def test_ema_step_applies_warmup_capped_weight():
    """A real _ema_step with warmup on uses retention = min(pi_ema, (1+n)/(10+n))."""
    pi_ema = 0.999
    r = _make_runner(pi_ema=pi_ema, actor_ema_warmup=True)
    assert r.cfg.actor_ema_warmup is True
    assert r.pi_avg is not None
    assert int(r.pi_avg.n_averaged) == 0

    live_p = _first_param(r.pi)
    avg_p = _first_param(r.pi_avg.module)

    # first step: avg == live → no-op regardless of weight; n becomes 1
    r._ema_step()
    assert torch.equal(avg_p, live_p)
    assert int(r.pi_avg.n_averaged) == 1

    # move the live policy away; step 2 reads n=1 → retention = min(0.999, 2/11)
    prev_avg = avg_p.detach().clone()
    with torch.no_grad():
        live_p.add_(3.0)
    r._ema_step()
    n_before = 1
    ret = min(pi_ema, (1 + n_before) / (10 + n_before))
    expected = ret * prev_avg + (1.0 - ret) * live_p.detach()
    assert torch.allclose(avg_p, expected), "warmup _ema_step did not apply min(pi_ema,(1+n)/(10+n))"
    assert int(r.pi_avg.n_averaged) == 2


def test_ema_step_warmup_off_matches_plain_pi_ema():
    """Warmup off → identical to the pre-Phase-10 fixed 1-pi_ema lerp."""
    pi_ema = 0.5
    r = _make_runner(pi_ema=pi_ema, actor_ema_warmup=False)
    live_p = _first_param(r.pi)
    avg_p = _first_param(r.pi_avg.module)
    r._ema_step()  # no-op (avg==live), n→1
    prev_avg = avg_p.detach().clone()
    with torch.no_grad():
        live_p.add_(3.0)
    r._ema_step()
    expected = pi_ema * prev_avg + (1.0 - pi_ema) * live_p.detach()
    assert torch.allclose(avg_p, expected)


# ------------------------------------------------------------------ TR-6.3
def test_pi_ema_zero_is_noop_with_warmup_flag():
    """pi_ema==0 → pi_avg is None → _ema_step is a safe no-op even if warmup set."""
    r = _make_runner(pi_ema=0.0, actor_ema_warmup=True)
    assert r.pi_avg is None
    r._ema_step()  # must not raise

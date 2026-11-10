"""AC-6 (Phase 6 T6): eprobe — evaluation-guided reset steering.

Faithful port of instantTrack ``train.py`` L808-1012 (tile selection / sweep /
failure spreading) plus the checkpoint control state (L1174-1177 save,
L1046-1051 resume). Default-off (``eprobe_share == 0``) → the whole subsystem
is inert: no probe simulator, no sweep, no ``set_focus`` call, ``ctrl is None``,
bit-exact identical to pre-T6. When enabled, the selection and spread math match
independent re-implementations of the reference formulas, and the eprobe state
round-trips through the checkpoint.
"""

from __future__ import annotations

import time

import pytest
import torch

from mimic.assemble import build_runner
from mimic.config import validate
from tasks.tracking.config.g1 import get_preset
from tasks.tracking.rl.checkpoint import build_ckpt, load_into_runner

_TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=8, buffer_steps=128,
)
# eprobe needs pi_ema>0 (the sweep rolls out the EMA policy). Keep tiles/leads
# tiny so the component + integration tests stay fast and deterministic.
_EP_ON = dict(
    pi_ema=0.995, eprobe_share=0.3, eprobe_active=4,
    eprobe_tile=8, eprobe_lead_min=1, eprobe_lead_max=2,
    eprobe_every=1, eprobe_start=0,
)


def _runner(**extra):
    return build_runner(preset_name="supermimic", backend="eager", device="cpu",
                        overrides={**_TINY, **extra})


def _base():
    return get_preset("supermimic")


# --------------------------------------------------------------------------- validate
def test_eprobe_share_requires_pi_ema():
    with pytest.raises(ValueError, match="eprobe_share > 0 requires pi_ema"):
        validate(_base().with_overrides(eprobe_share=0.3))      # pi_ema defaults 0
    validate(_base().with_overrides(eprobe_share=0.3, pi_ema=0.995))


def test_eprobe_async_requires_share():
    with pytest.raises(ValueError, match="eprobe_async requires eprobe_share"):
        validate(_base().with_overrides(eprobe_async=20, pi_ema=0.995))


def test_eprobe_async_requires_graph():
    with pytest.raises(ValueError, match="eprobe_async requires eprobe_graph"):
        validate(_base().with_overrides(eprobe_async=20, eprobe_share=0.3, pi_ema=0.995))
    # T7 rule: eprobe_graph → collect_graph → graph_early (mirrors instantTrack L795).
    # The accepted branch must satisfy the whole rule chain.
    validate(_base().with_overrides(eprobe_async=20, eprobe_share=0.3,
                                    eprobe_graph=True, collect_graph=True,
                                    graph_early=True, pi_ema=0.995))   # accepted


# --------------------------------------------------------------------------- TR-6.3 default-off inert
def test_default_off_is_inert():
    r = _runner()                          # eprobe_share defaults 0
    assert r.ep_enabled is False
    assert not hasattr(r, "penv")          # no probe simulator built
    assert getattr(r, "ep_fail", None) is None
    ck = build_ckpt(r, full=True, it=0)
    assert ck["ctrl"] is None              # off → ctrl None (TR-6.2 / TR-6.3)


def test_eprobe_graph_falls_back_to_eager(capsys):
    # T6 wires the numerically-identical eager sweep; graph/async capture is
    # deferred to T7 alongside collect_graph. The fallback must not crash.
    # collect_graph+graph_early satisfy the T7 validate rule (eprobe_graph→collect_graph);
    # on eager CPU the graph capture is inert, so the eager-sweep fallback still fires.
    r = _runner(**_EP_ON, eprobe_graph=True, collect_graph=True, graph_early=True)
    assert r.ep_enabled
    assert "using eager sweep (numerically identical)" in capsys.readouterr().out


# --------------------------------------------------------------------------- TR-6.1 selection math
def _oracle_select(score, age, p):
    n = score.numel()
    if p == n:
        return torch.arange(n, device=score.device)
    nf = min(int((score > 0).sum()), p // 2)
    hot = torch.argsort(score, descending=True)[:nf]
    a = age.clone()
    a[hot] = -1
    rest = torch.argsort(a, descending=True)[: p - nf]
    return torch.cat((hot, rest))


def test_eprobe_select_matches_oracle():
    r = _runner(**_EP_ON)
    n = r.ep_n_tile
    assert r.ep_p < n, "test needs ep_p < ep_n_tile to exercise the selection branch"
    r.ep_tile_score = (torch.arange(n, device=r.dev, dtype=torch.float) % 5) - 2.0
    r.ep_tile_age = torch.arange(n, device=r.dev) * 7 + 3
    got = r._eprobe_select()
    assert torch.equal(got, _oracle_select(r.ep_tile_score, r.ep_tile_age, r.ep_p))
    assert got.numel() == r.ep_p


# --------------------------------------------------------------------------- TR-6.1 failure-spread math
def _oracle_spread(ep_fail, ep_next, num_bins, win):
    w, q = ep_fail.clone(), ep_fail.clone()
    nb = torch.arange(num_bins, device=ep_fail.device)
    for _ in range(win):                              # q[b] = sum of w over b .. b+win (same clip)
        w = w[ep_next] * (ep_next != nb).float()
        q += w
    return q


def _spy_set_focus(r):
    cap: dict = {}

    def spy(q, share):
        cap["q"] = q.detach().clone()
        cap["share"] = share

    orig = r.env.set_focus
    r.env.set_focus = spy
    return cap, orig


def test_eprobe_finish_spread_matches_oracle():
    r = _runner(**_EP_ON, eprobe_decay=1.0, eprobe_win=3)
    nb = r.motion.num_bins
    r.ep_fail = torch.zeros(nb, device=r.dev)
    r.ep_fail[nb // 2] = 1.0                       # one failure at a mid-clip bin
    cap, orig = _spy_set_focus(r)
    try:
        fail_f = torch.full((r.ep_p,), -1, dtype=torch.long, device=r.dev)  # no new failures
        r._eprobe_finish(0, 1, time.time(), fail_f)
    finally:
        r.env.set_focus = orig
    assert "q" in cap and "share" in cap, "set_focus must be called when ep_fail > 0"
    assert cap["share"] == pytest.approx(0.3)
    want = _oracle_spread(r.ep_fail, r.ep_next, nb, 3)
    assert torch.allclose(cap["q"], want / want.sum(), atol=1e-7)
    assert torch.allclose(cap["q"].sum(), torch.tensor(1.0, device=r.dev), atol=1e-6)


def test_eprobe_finish_no_focus_when_no_failures():
    r = _runner(**_EP_ON, eprobe_decay=1.0, eprobe_win=3)
    r.ep_fail = torch.zeros(r.motion.num_bins, device=r.dev)
    cap, orig = _spy_set_focus(r)
    try:
        fail_f = torch.full((r.ep_p,), -1, dtype=torch.long, device=r.dev)
        r._eprobe_finish(0, 1, time.time(), fail_f)
    finally:
        r.env.set_focus = orig
    assert cap == {}, "set_focus must NOT be called when ep_fail.sum() == 0"


# --------------------------------------------------------------------------- TR-6.2 checkpoint ctrl
def test_eprobe_ctrl_roundtrip(tmp_path):
    r1 = _runner(**_EP_ON)
    nb = r1.motion.num_bins
    r1.ep_fail = torch.linspace(0.0, 2.0, nb, device=r1.dev)
    pert = torch.rand(nb, device=r1.dev) + 0.01
    r1.env.bin_w_avg.copy_(pert / pert.sum())
    r1.env.bin_G.copy_(torch.linspace(0.0, 1.0, nb, device=r1.dev))
    r1.env.set_focus(torch.full((nb,), 1.0 / nb, device=r1.dev), 0.3)

    ck = build_ckpt(r1, full=True, it=0, wall_time=0.0)
    assert ck["ctrl"] is not None
    assert torch.equal(ck["ctrl"]["ep_fail"], r1.ep_fail.detach().cpu())
    assert ck["ctrl"]["focus_q"] is not None
    assert set(ck["ctrl"]["env_bins"]) == {"bin_G", "bin_fail", "bin_w_avg"}

    r2 = _runner(**_EP_ON)                       # fresh runner: ep_fail starts at zeros
    load_into_runner(r2, ck, map_location="cpu")
    assert torch.equal(r2.ep_fail.cpu(), r1.ep_fail.detach().cpu())
    assert torch.equal(r2.env.bin_w_avg.cpu(), r1.env.bin_w_avg.cpu())
    assert torch.equal(r2.env.bin_G.cpu(), r1.env.bin_G.cpu())
    assert r2.env.focus_q is not None
    assert float(r2.env.focus_share) == pytest.approx(0.3)


def test_eprobe_ctrl_none_loads_into_enabled_runner():
    # old / off checkpoint (ctrl missing or None) must load into an eprobe-enabled
    # runner without error and leave its eprobe state untouched.
    r = _runner(**_EP_ON)
    before = r.ep_fail.clone()
    ck = {"wm": r.wm.state_dict(), "pi": r.pi.state_dict(), "pi_live": r.pi.state_dict(),
          "iteration": 0, "sim_steps": 0, "wall_time": 0.0, "args": {}, "ctrl": None}
    load_into_runner(r, ck, map_location="cpu")
    assert torch.equal(r.ep_fail, before)


# --------------------------------------------------------------------------- integration
def test_eprobe_full_iter_runs_sweep(capsys):
    r = _runner(**_EP_ON, iterations=2)
    rc = r.run()
    assert rc == 0
    out = capsys.readouterr().out
    assert "--eprobe it 0" in out                 # sweep cadence: start=0, every=1

"""Phase 1b-2 (AC-4 / AC-5 / AC-6): cuda_graph backend smoke + eager equivalence.

The cuda_graph backend captures ``wm_update`` / ``policy_update`` once the replay buffer
is full and replays them thereafter. Graphed RNG runs on a different stream, so outputs
are NOT bit-identical to eager — the equivalence contract (NFR-1 / AC-5) is that the
eager-vs-graph divergence stays within the eager-vs-eager sampling RNG noise floor.

Calibration (probe /tmp/probe_equiv2.py, floor=1.0, 14 iters):

    key    E0-E1 floor   E0-G floor   ratio
    wm     8.63e-01      8.66e-01     1.00
    wm8    4.76e-01      6.52e-01     1.37
    pi     4.83e-01      1.37e-01     0.28
    v      2.40e-02      2.65e-02     1.10
    ir     1.03e-01      4.40e-02     0.43
    surv   3.19e-01      1.13e-01     0.35

Worst ratio = 1.37 (wm8), 0 NaN in the graph trace. The test asserts graph diff <=
``SAFETY`` x noise-floor diff (plus an absolute slack) for every key; ``SAFETY=2.0`` is a
robust bound that still catches genuine numerical bugs (which would diverge >> 2x).
"""

from __future__ import annotations

import math

import pytest
import torch

from mimic.assemble import build_runner

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for cuda_graph backend")

# Small, capture-eligible config: buffer_steps == warmup_steps so the buffer is full
# (size == T) from iteration 0, keeping sample bounds constant and capture-stable.
# muon + fused_adam + no_sync + contact_reward exercise every capture hard dep.
# Phase 6 (T8) turned the scheduling / eprobe / lr flags ON in the instanttrack
# preset. This test predates Phase 6 and asserts cuda_graph wm/pi capture
# equivalence; pin those flags back off so its behavior is byte-identical to
# pre-T8 (the flags are exercised separately in test_perf_flags / test_eprobe).
_P6_OFF = dict(
    pi_ema=0.0, fused_rot=False, batch_goal_enc=False,
    lr_decay_ret=0.0, lr_decay_by=0, pi_anneal_len=0,
    reset_masked=False,
    eprobe_share=0.0, eprobe_graph=False, eprobe_async=0, eprobe_active=0,
    eprobe_start=1250, eprobe_every=250, eprobe_decay=0.5,
    collect_graph=False, graph_early=False,
    overlap_collect=False, overlap_wm=False, overlap_critic=False,
    static_compile=False, compile_more=False,
)
_BASE_OV = dict(
    num_envs=8, iterations=14, warmup_steps=32, buffer_steps=32,
    pi_batch=32, wm_batch=32, wm_batches=1, wm_only_iters=0,
    amp="none", log_every=1_000_000,
    wm_opt="muon", pi_opt="muon", fused_adam=True, no_sync=True, contact_reward=True,
    **_P6_OFF,
)
_KEYS = ["wm", "wm8", "pi", "v", "ir", "surv"]
_FLOOR = 1.0  # denominator floor so near-zero losses don't blow up the ratio
_SAFETY = 2.0  # graph diff must be <= SAFETY x eager-vs-eager noise floor
_ABS_SLACK = 1e-3


def _fill_lr(runner, it):
    lr = runner.lr_at(it)
    for o in (runner.opt_wm, runner.opt_pi, runner.opt_v):
        for gparam in o.param_groups:
            val = lr * (runner.cfg.pi_lr_mult if o is runner.opt_pi else 1.0)
            if torch.is_tensor(gparam["lr"]):
                gparam["lr"].fill_(val)
            else:
                gparam["lr"] = val


def _trace(backend: str, seed: int):
    """Run one training trace and return (per-iter scalar rows, capture_flags)."""
    ov = dict(_BASE_OV)
    ov["seed"] = seed
    runner = build_runner(preset_name="instanttrack", backend=backend, device="cuda", overrides=ov)
    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    runner.collect(runner.cfg.warmup_steps, stats)
    rows = []
    for it in range(runner.cfg.iterations):
        _fill_lr(runner, it)
        runner.step_acc += 1.0 / runner.cfg.utd
        n = int(runner.step_acc)
        runner.step_acc -= n
        runner.collect(n, stats)
        l = e8 = None
        for _ in range(runner.cfg.wm_batches):
            l, e8 = runner._g_wm()
        row = {"wm": float(l), "wm8": float(e8)}
        pl, vl, ir, gn, surv = runner._g_pi()
        row.update(pi=float(pl), v=float(vl), ir=float(ir), surv=float(surv))
        rows.append(row)
    captured = None
    g_wm, g_pi = getattr(runner, "_g_wm", None), getattr(runner, "_g_pi", None)
    if g_wm is not None and hasattr(g_wm, "graph"):
        captured = (g_wm.graph is not None, g_pi.graph is not None)
    del runner
    torch.cuda.empty_cache()
    return rows, captured


def _rel_floor(a, b):
    a = torch.tensor([float(x) for x in a])
    b = torch.tensor([float(x) for x in b])
    denom = a.abs().clamp(min=_FLOOR)
    return ((a - b).abs() / denom).max().item()


# --------------------------------------------------------------------------- AC-4
def test_cudagraph_smoke_runs_and_captures(capsys):
    ov = dict(_BASE_OV)
    ov["iterations"] = 6  # enough for warmup(3) + capture(1) + replay(2)
    runner = build_runner(preset_name="instanttrack", backend="cuda_graph", device="cuda", overrides=ov)
    # --- AC-6 hard-dep assertions on the constructed runner (code-level, TR-14.3) ---
    assert type(runner).__name__ == "CUDAGraphRunner"
    assert runner.capturable is True
    # (a) LR is a 0-dim cuda tensor, filled every iter by run()
    lr = runner.opt_pi.param_groups[0]["lr"]
    assert torch.is_tensor(lr) and lr.dim() == 0 and lr.device.type == "cuda"
    # (b) norms run no_sync inside the captured update
    assert runner.wm.inc_norm.no_sync is True
    assert runner.pi.obs_norm.no_sync is True
    assert runner.critic.norm.no_sync is True
    # (c)/(d): capturable selects the device fixed-size sampling branch + loop_cumprod
    assert runner.capturable is True
    # (e) device-bool non-finite gate counter lives on the device
    assert isinstance(runner.nonfinite, torch.Tensor) and runner.nonfinite.device.type == "cuda"
    # capture-safety: feet must be a device tensor, not a Python list (list indexing
    # is unsupported during graph capture)
    assert isinstance(runner.mdp.feet, torch.Tensor) and runner.mdp.feet.device.type == "cuda"
    # --- run end-to-end ---
    rc = runner.train()
    out = capsys.readouterr().out
    assert rc == 0, f"train() returned {rc}"
    assert "done:" in out
    # both graphs were actually captured (not silently running eager the whole time)
    assert runner._g_wm.graph is not None
    assert runner._g_pi.graph is not None
    del runner
    torch.cuda.empty_cache()


# --------------------------------------------------------------- AC-5 + AC-6(e)
def test_cudagraph_equivalent_to_eager_within_noise_floor():
    e0, _ = _trace("eager", 0)
    e1, _ = _trace("eager", 1)
    g, g_captured = _trace("cuda_graph", 0)

    # the graph path must actually have captured
    assert g_captured == (True, True), "cuda_graph trace did not capture both graphs"

    # no non-finite scalars anywhere in the graph trace
    all_g = [v for row in g for v in row.values()]
    assert all(math.isfinite(v) for v in all_g), "cuda_graph produced non-finite scalars"

    # graph divergence must stay within SAFETY x the eager-vs-eager RNG noise floor
    for k in _KEYS:
        d_e = _rel_floor([r[k] for r in e0], [r[k] for r in e1])
        d_g = _rel_floor([r[k] for r in e0], [r[k] for r in g])
        assert d_g <= d_e * _SAFETY + _ABS_SLACK, (
            f"{k}: graph diff {d_g:.3e} exceeds {_SAFETY}x noise floor {d_e:.3e}"
        )

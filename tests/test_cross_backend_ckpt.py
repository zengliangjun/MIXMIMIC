"""Phase 4 (AC-3): checkpoint cross-backend eval equivalence (eager <-> cuda_graph).

The on-disk checkpoint layout is backend-agnostic: both ``EagerRunner`` and
``CUDAGraphRunner`` hold the same ``wm`` / ``pi`` / ``critic`` + ``opt_*``
attributes and share ``tasks.tracking.rl.checkpoint``. A policy trained on one
backend must therefore be *evaluable* on the other, while *resuming training*
across backends stays rejected (``structural_signature`` includes ``cfg.backend``).

This file verifies both directions of that contract:

  * TR-3.1: a ckpt trained on backend A, loaded for ``--play`` on backend B,
    reproduces the same eval outputs (first-frame obs + cumulative normalized
    return) as evaluating it on its native backend. Eval is bit-stable across
    backends because the graph capture only wraps the *training* updates
    (``_g_wm`` / ``_g_pi``), not the eval forward pass — so identical weights +
    identical seed -> identical trajectory, asserted under the harness ``fp32``
    mode.
  * TR-3.2: resuming a ckpt across backends raises ``ValueError``
    (``assert_resume_compatible``, G6). This part is CPU-runnable so it runs
    even without CUDA (mirrors ``test_checkpoint.py``).
"""

from __future__ import annotations

import math

import pytest
import torch

from mimic.assemble import build_runner
from tasks.tracking.config.g1 import get_preset
from tasks.tracking.mdp import rewards as R
from tasks.tracking.rl.checkpoint import (
    assert_resume_compatible,
    load_checkpoint,
)
from tests.equiv import assert_close

_CUDA = torch.cuda.is_available()

# Phase 6 (T8) turned the scheduling / eprobe / lr flags ON in the instanttrack
# preset. This test predates Phase 6 and asserts cross-backend eval equivalence;
# pin those flags back off in both training and eval runners so behavior is
# byte-identical to pre-T8 (the flags are exercised separately in test_perf_flags).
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

# Tiny eager config (same magnitude as test_train_smoke._TINY) for producing a
# fast eager-trained checkpoint on CUDA.
_EAGER_OV = dict(
    num_envs=4, iterations=2, wm_only_iters=0, log_every=1_000_000,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=16, buffer_steps=128,
    seed=0, **_P6_OFF,
)
# Tiny capture-eligible cuda_graph config (mirrors test_cudagraph._BASE_OV):
# buffer_steps == warmup_steps so the buffer is full from iter 0, and muon +
# fused_adam + no_sync + contact_reward exercise every capture hard dep.
_GRAPH_OV = dict(
    num_envs=8, iterations=8, warmup_steps=32, buffer_steps=32,
    pi_batch=32, wm_batch=32, wm_batches=1, wm_only_iters=0, amp="none",
    log_every=1_000_000, wm_opt="muon", pi_opt="muon",
    fused_adam=True, no_sync=True, contact_reward=True, seed=0, **_P6_OFF,
)
# Fixed seed for the *eval* runners (independent of training seed) so the two
# backends comparing the same ckpt start from an identical env state.
_EVAL_SEED = 7


def _train_ckpt(tmp_path, name: str, backend: str, ov: dict) -> str:
    """Train ``backend`` on ``tmp_path/name`` and return the path to last.pt."""
    run_dir = tmp_path / name
    full_ov = dict(ov)
    full_ov.update(run_dir=str(run_dir))
    runner = build_runner(preset_name="instanttrack", backend=backend,
                          device="cuda", overrides=full_ov)
    try:
        rc = runner.train()
        assert rc == 0, f"{backend} train() returned {rc}"
    finally:
        del runner
        torch.cuda.empty_cache()
    last = run_dir / "last.pt"
    assert last.exists(), f"{backend} did not write last.pt"
    return str(last)


def _eval_capture(runner, n_episodes: int = 2):
    """Mirror ``EagerRunner.evaluate`` but return full-precision outputs.

    Returns ``(first_frame_obs, mean_normalized_return)`` so the test can assert
    equivalence without parsing the ``:.4f`` rounded print line.
    """
    env = runner.env
    assert env.eval_mode, "evaluate() requires eval_mode (cfg.play=True)"
    first_obs = env.observe().clone()
    rets = []
    while len(rets) < n_episodes:
        o = env.observe()
        fresh = env.ep_step == 0
        runner.obs_hist = torch.where(
            fresh[:, None, None], o.unsqueeze(1).expand_as(runner.obs_hist),
            torch.cat((runner.obs_hist[:, 1:], o.unsqueeze(1)), 1),
        )
        g = runner.motion.goal(env.f, runner.K)
        a = runner.pi(runner.obs_hist, g)  # no action noise in eval
        out = env.step(a)
        done = out["done"]
        if bool(done.any()):
            ids = done.nonzero(as_tuple=False).squeeze(-1)
            T = env.ep_step[ids].float()
            rets.extend((env.ep_ret[ids] / (T * R.MAX_STEP_REWARD)).tolist())
            env.reset(ids)
    mean_ret = sum(rets) / max(len(rets), 1)
    return first_obs, mean_ret


def _play_eval(backend: str, ckpt_path: str):
    """Build a fresh play runner on ``backend``, load ``ckpt_path``, capture eval."""
    ov = dict(play=True, ckpt=ckpt_path, seed=_EVAL_SEED, num_envs=4)
    ov.update(_P6_OFF)   # pin Phase-6 flags off (match the training config)
    if backend == "cuda_graph":
        # validate() requires these for any cuda_graph construction (G6).
        ov.update(fused_adam=True, no_sync=True)
    runner = build_runner(preset_name="instanttrack", backend=backend,
                          device="cuda", overrides=ov)
    try:
        return _eval_capture(runner, n_episodes=2)
    finally:
        del runner
        torch.cuda.empty_cache()


@pytest.mark.skipif(not _CUDA, reason="CUDA required for cuda_graph backend")
def test_cross_backend_eval_equivalence(tmp_path):
    """TR-3.1: same ckpt, evaluated on eager vs cuda_graph, agrees (fp32 mode)."""
    eager_ckpt = _train_ckpt(tmp_path, "eager", "eager", _EAGER_OV)
    graph_ckpt = _train_ckpt(tmp_path, "graph", "cuda_graph", _GRAPH_OV)

    # eager ckpt evaluated on its native backend vs on cuda_graph
    o_ee, r_ee = _play_eval("eager", eager_ckpt)
    o_ge, r_ge = _play_eval("cuda_graph", eager_ckpt)
    # graph ckpt evaluated on its native backend vs on eager
    o_gg, r_gg = _play_eval("cuda_graph", graph_ckpt)
    o_eg, r_eg = _play_eval("eager", graph_ckpt)

    # eval must have actually run (finite returns, not the 0/1 fallback)
    for label, val in (("r_ee", r_ee), ("r_ge", r_ge), ("r_gg", r_gg), ("r_eg", r_eg)):
        assert math.isfinite(val), f"{label}={val!r} non-finite (eval did not run)"

    # Cross-backend eval of the SAME ckpt must reproduce native eval. The eval
    # forward pass is backend-independent (graph capture wraps only the training
    # updates), so identical weights + identical seed -> fp32-level agreement.
    assert_close(o_ge, o_ee, "fp32", kind="rel")   # first-frame obs
    assert_close(r_ge, r_ee, "fp32", kind="abs")   # cumulative normalized return
    assert_close(o_eg, o_gg, "fp32", kind="rel")
    assert_close(r_eg, r_gg, "fp32", kind="abs")


def test_cross_backend_resume_is_rejected(tmp_path):
    """TR-3.2: resuming across backends raises ValueError (G6, Phase 2 preserved).

    CPU-runnable: train a tiny eager ckpt on CPU, then assert that a cuda_graph
    config (same architecture, only backend differs) rejects it via
    ``assert_resume_compatible``. ``structural_signature`` includes ``cfg.backend``.
    """
    ov = dict(
        num_envs=4, iterations=1, wm_only_iters=0, log_every=1_000_000,
        pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=16, buffer_steps=128,
        run_dir=str(tmp_path), seed=0,
    )
    runner = build_runner(preset_name="supermimic", backend="eager",
                          device="cpu", overrides=ov)
    try:
        assert runner.train() == 0
    finally:
        del runner
    ck = load_checkpoint(str(tmp_path / "last.pt"), map_location="cpu")

    # Same architecture (supermimic defaults), only the backend flips to
    # cuda_graph -> signature must differ -> ValueError.
    graph_cfg = get_preset("supermimic").with_overrides(
        backend="cuda_graph", fused_adam=True, no_sync=True,
    )
    with pytest.raises(ValueError, match="structure mismatch"):
        assert_resume_compatible(graph_cfg, ck)

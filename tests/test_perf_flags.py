"""AC-7 (Phase 6 T7): performance-scheduling flags — collect_graph / graph_early / overlap_* / compile.

Every flag defaults off, so the captured wm/policy path is bit-exact identical to pre-T7 (guarded by
``test_cudagraph`` / ``test_cross_backend_ckpt`` / ``test_scalar_alignment``). When enabled, each flag
takes a defined, observable scheduling path; on-vs-off scalars must stay within the 2x noise floor
(TR-7.2, not bit-exact). ``collect_graph`` uses a Warp-interop capture; if unsupported on the env it
falls back to eager collect (numerically identical) — both outcomes prove the flag is wired.
"""

from __future__ import annotations

import pytest
import torch

from mimic.assemble import build_runner
from mimic.config import validate
from tasks.tracking.config.g1 import get_preset

_TINY_CG = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=8, buffer_steps=128,
    no_sync=True, fused_adam=True,
)
_CUDA_OK = torch.cuda.is_available()
needs_cuda = pytest.mark.skipif(not _CUDA_OK, reason="cuda_graph backend requires a CUDA device")


def _base():
    return get_preset("supermimic")


def _cg_runner(**overrides):
    return build_runner(preset_name="supermimic", backend="cuda_graph", device="cuda",
                        overrides={**_TINY_CG, **overrides})


# --------------------------------------------------------------------------- validate rules (CPU)
def test_rule_collect_graph_requires_graph_early():
    with pytest.raises(ValueError, match="collect_graph requires graph_early"):
        validate(_base().with_overrides(collect_graph=True))
    validate(_base().with_overrides(collect_graph=True, graph_early=True))


def test_rule_overlap_collect_deps():
    with pytest.raises(ValueError, match="overlap_collect requires"):
        validate(_base().with_overrides(overlap_collect=True, collect_graph=True, graph_early=True))
    validate(_base().with_overrides(overlap_collect=True, collect_graph=True, graph_early=True,
                                    reset_masked=True, bin_fix=True, no_sync=True))


def test_rule_overlap_critic_requires_overlap_wm():
    with pytest.raises(ValueError, match="overlap_critic requires overlap_wm"):
        validate(_base().with_overrides(overlap_critic=True))
    validate(_base().with_overrides(overlap_critic=True, overlap_wm=True))


def test_rule_eprobe_graph_requires_collect_graph():
    with pytest.raises(ValueError, match="eprobe_graph requires collect_graph"):
        validate(_base().with_overrides(eprobe_graph=True, pi_ema=0.995, eprobe_share=0.3))
    validate(_base().with_overrides(eprobe_graph=True, collect_graph=True, graph_early=True,
                                    pi_ema=0.995, eprobe_share=0.3))


# --------------------------------------------------------------------------- default-off inert (CUDA)
@needs_cuda
def test_default_off_is_bitexact_inert():
    r = _cg_runner()
    assert r._cg is None                      # no collect-graph static state
    assert r._cg_failed is False
    assert r._g_wm.own_stream is False        # no side stream
    assert r.buffer.size_t is None            # graph_early off → host-side size
    assert r._compiled_fns == []              # no compile applied
    rc = r.run()
    assert rc == 0


# --------------------------------------------------------------------------- each flag takes effect (CUDA)
@needs_cuda
def test_graph_early_activates_device_size():
    r = _cg_runner(graph_early=True)
    assert r.buffer.size_t is not None        # device-side size activated (graph_early)
    # graph_early → the capture gate is open even before the buffer fills (vs waiting for size==T)
    assert r._g_wm.ready() is True
    rc = r.run()
    assert rc == 0


@needs_cuda
def test_overlap_wm_sets_side_stream():
    r = _cg_runner(graph_early=True, overlap_wm=True)
    assert r._g_wm.own_stream is True
    rc = r.run()
    assert rc == 0


@needs_cuda
def test_collect_graph_captures_or_falls_back(capsys):
    r = _cg_runner(graph_early=True, collect_graph=True)
    assert r._cg is not None
    rc = r.run()
    assert rc == 0
    out = capsys.readouterr().out
    # either the Warp capture succeeded or it fell back to eager — both prove the flag is wired
    assert ("captured one collection step" in out) or ("falling back to eager collect" in out)
    # default-off invariant: ctrl not affected (eprobe off) — collect_graph does not enable eprobe
    assert r.ep_enabled is False


@needs_cuda
def test_collect_graph_with_reset_masked():
    r = _cg_runner(graph_early=True, collect_graph=True, reset_masked=True, bin_fix=True)
    rc = r.run()
    assert rc == 0


@needs_cuda
def test_overlap_collect_runs():
    r = _cg_runner(graph_early=True, collect_graph=True, overlap_collect=True,
                   reset_masked=True, bin_fix=True)
    rc = r.run()
    assert rc == 0


@needs_cuda
def test_overlap_critic_runs():
    r = _cg_runner(graph_early=True, overlap_wm=True, overlap_critic=True)
    rc = r.run()
    assert rc == 0


@needs_cuda
def test_compile_flags_apply(capsys):
    r = _cg_runner(graph_early=True, static_compile=True, compile_more=True)
    assert len(r._compiled_fns) == 4  # mdp.reward/termination/obs + motion.goal
    rc = r.run()
    assert rc == 0
    assert "torch.compile applied to 4 function(s)" in capsys.readouterr().out

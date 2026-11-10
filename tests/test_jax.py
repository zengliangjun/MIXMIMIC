"""Phase 1b-3 (AC-7): jax_1gpu runner CPU smoke.

Asserts that ``build_runner(..., backend="jax_1gpu")`` constructs a ``JaxRunner`` and
runs one iteration end-to-end on CPU, emitting the ``done:`` line. Skips when jax is
not installed so the full suite stays green in jax-less environments (NFR-3).
"""

from __future__ import annotations

import importlib.util
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # force CPU; set before any jax import

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="jax required for jax_1gpu backend"
)

from mimic.assemble import build_runner

# Phase 6 (T8) turned the scheduling / eprobe / lr flags ON in the instanttrack
# preset. The jax_1gpu backend does not implement these PyTorch-runner features;
# pin them off so this jax construction smoke stays byte-identical to pre-T8.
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


def test_jax_runner_cpu_smoke(capsys):
    runner = build_runner(
        preset_name="instanttrack", backend="jax_1gpu", device="cpu",
        overrides={**_P6_OFF, "iterations": 1},
    )
    assert type(runner).__name__ == "JaxRunner"
    rc = runner.train()
    out = capsys.readouterr().out
    assert rc == 0, f"JaxRunner.train() returned {rc}"
    assert "done:" in out

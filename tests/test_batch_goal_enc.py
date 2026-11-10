"""Phase 6 T3 (AC-3): batch_goal_enc wiring — pre-encode all H x B policy goals.

Faithful to instantTrack ``train.py`` L509-512: when ``batch_goal_enc`` is on,
``policy_update`` encodes every imagined-step goal in one batched call
(``Z = pi.encode(G_all)``, shape ``(H, B, z)``) and passes ``Z[t]`` into the rollout;
when off, ``pi.forward`` encodes per-sample each step. The two paths are numerically
identical (same ``pi.encode`` over the same goals), so on/off must be bit-exact for a
fixed seed — guarding ``test_scalar_alignment`` (all flags off).
"""

from __future__ import annotations

import pytest
import torch

from mimic.assemble import build_runner
from mimic.config import validate
from tasks.tracking.config.g1 import get_preset

DEV = "cpu"
_TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=16, buffer_steps=128,
)


def _build(batch_goal_enc: bool):
    return build_runner("supermimic", backend="eager", device=DEV,
                        overrides={**_TINY, "batch_goal_enc": batch_goal_enc, "seed": 0})


def _fill_then_update(runner, spy_encode: bool):
    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    runner.collect(16, stats)  # fill the replay buffer (not recorded by the spy)
    calls = []
    if spy_encode:
        orig = runner.pi.encode

        def spy(g):
            calls.append(tuple(g.shape))
            return orig(g)

        runner.pi.encode = spy  # instance attr shadows the method -> forward sees it too
    runner.policy_update()
    return calls


def test_validate_accepts_batch_goal_enc():
    validate(get_preset("supermimic").with_overrides(batch_goal_enc=True))
    validate(get_preset("supermimic").with_overrides(batch_goal_enc=False))


def test_wiring_on_pre_encodes_batched_off_per_sample():
    r_on = _build(True)
    r_off = _build(False)
    HZ, B = r_on.HZ, r_on.cfg.pi_batch

    calls_on = _fill_then_update(r_on, spy_encode=True)
    calls_off = _fill_then_update(r_off, spy_encode=True)

    # ON: exactly one batched encode over all H x B goals, passed as (H, B, goal)
    # (matching instantTrack L511-512: pi.encode(G_all) with G_all viewed (H, B, -1));
    # OFF: one (B, goal) encode per imagined step.
    assert len(calls_on) == 1, f"expected 1 batched encode, got {calls_on}"
    assert calls_on[0][0] == HZ and calls_on[0][1] == B, (calls_on, HZ, B)
    assert len(calls_off) == HZ, f"expected {HZ} per-step encodes, got {len(calls_off)}"
    assert all(s[0] == B for s in calls_off), calls_off


def test_on_off_numerically_equivalent():
    """Same seed + same config (only batch_goal_enc differs) → policy weights
    after one policy_update are equal to floating-point noise. The encoding math
    is unchanged; the only difference is batched vs per-sample GEMM reduction
    order (measured max abs diff ~4e-8), far below the scalar_alignment 2e-5 tol."""
    r_off = _build(False)
    _fill_then_update(r_off, spy_encode=False)
    r_on = _build(True)
    _fill_then_update(r_on, spy_encode=False)

    sd_off, sd_on = r_off.pi.state_dict(), r_on.pi.state_dict()
    assert set(sd_off) == set(sd_on)
    max_diff = 0.0
    for k in sd_off:
        d = (sd_off[k].float() - sd_on[k].float()).abs().max().item()
        max_diff = max(max_diff, d)
    assert max_diff < 1e-6, f"on/off pi params differ by {max_diff} (expected FP noise < 1e-6)"

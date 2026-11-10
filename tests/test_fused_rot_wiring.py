"""Phase 6 T2 (AC-2): fused_rot wiring — preset flag → rotations.ELEMENTWISE global.

Faithful to instantTrack ``train.py`` (``rotations.ELEMENTWISE = args.fused_rot``,
L199): a single process-global selects the 3x3 product path for every caller
(kinematics / state / motion / nets / mdp / so3_exp). ``mm3`` / ``mv3`` keep an
explicit ``elementwise=`` override (used by ``test_l1_equiv``) that takes precedence
over the global; when omitted the global is consulted.

Default-off (``fused_rot=False``) must leave the global ``False`` → matmul path →
bit-exact identical to pre-Phase-6 (guards ``test_scalar_alignment`` / ``test_l1_equiv``).
"""

from __future__ import annotations

import pytest
import torch

from mimic.assemble import build_runner
from mimic.config import validate
from tasks.tracking.config.g1 import get_preset
import mimicore.rotations as rot

DEV = "cpu"
TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=100,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=8, buffer_steps=64,
)


def _make_runner(**extra):
    ov = dict(TINY)
    ov.update(extra)
    return build_runner("supermimic", backend="eager", device=DEV, overrides=ov)


def test_validate_accepts_fused_rot():
    validate(get_preset("supermimic").with_overrides(fused_rot=True))
    validate(get_preset("supermimic").with_overrides(fused_rot=False))


def test_fused_rot_true_sets_global_elementwise():
    # conftest resets ELEMENTWISE=False before each test; building a runner with
    # fused_rot=True must flip it to True (and keep it after construction).
    assert rot.ELEMENTWISE is False
    _make_runner(fused_rot=True)
    assert rot.ELEMENTWISE is True


def test_fused_rot_false_leaves_global_matmul():
    _make_runner(fused_rot=False)
    assert rot.ELEMENTWISE is False


def test_global_drives_mm3_mv3_when_no_explicit_arg():
    """When elementwise= is omitted, mm3/mv3 consult the global; an explicit arg
    always overrides it (so test_l1_equiv can pin both paths regardless of global)."""
    torch.manual_seed(0)
    A = torch.randn(8, 3, 3)
    B = torch.randn(8, 3, 3)
    v = torch.randn(8, 3)

    rot.ELEMENTWISE = True
    assert torch.equal(rot.mm3(A, B), rot.mm3(A, B, elementwise=True))
    assert torch.equal(rot.mv3(A, v), rot.mv3(A, v, elementwise=True))
    # explicit False overrides the True global
    assert torch.equal(rot.mm3(A, B, elementwise=False), A @ B)

    rot.ELEMENTWISE = False
    assert torch.equal(rot.mm3(A, B), rot.mm3(A, B, elementwise=False))
    assert torch.equal(rot.mv3(A, v), rot.mv3(A, v, elementwise=False))
    # explicit True overrides the False global
    assert torch.equal(rot.mm3(A, B, elementwise=True),
                       (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2))


def test_fused_rot_runs_without_crash():
    # End-to-end smoke: a 1-iter eager run with fused_rot=True must not crash
    # (exercises the elementwise path through kinematics / motion / nets / mdp).
    r = _make_runner(fused_rot=True)
    assert r.train() == 0

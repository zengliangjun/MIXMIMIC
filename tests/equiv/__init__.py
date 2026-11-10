"""Reusable cross-backend equivalence harness (Phase 4, AC-1 / AC-2).

Three assertion modes, mirroring xmimic ``tests/test_fast_equiv.py``:

  * ``exact`` — bitwise / fp32-ulp; atol 1e-6 (TOL["exact"]).
  * ``fp32``  — same math, different summation order; atol 2e-5 (TOL["fp32"]).
  * ``bf16``  — as-trained deviation; threshold is **self-calibrated**, never a
    magic constant: ``max(ref's own bf16 error, 2-ulp chaos floor, 1e-3)``.

Public API:
    assert_close(actual, ref, mode, *, kind="rel", tol=None)
    calibrate_bf16(fn, args) -> {own_bf16_err, chaos_floor, threshold}
    perturb_ulp(tree, seed, ulps)
    max_rel(a, b) / max_abs(a, b)

Which existing tests use which mode (AC-2 traceability):
    tests/test_jax_equiv.py   — component-level jax ↔ torch, **fp32** mode,
                                max-abs ≤ 1e-5 (tighter than harness default 2e-5).
    tests/test_cudagraph.py   — 14-iter eager ↔ cuda_graph, **noise-floor-ratio**
                                mode: graph diff ≤ SAFETY(2.0) × eager-vs-eager
                                sampling noise floor (cuda_graph RNG streams differ,
                                so bit-exact is impossible; this is the G5 contract).
    tests/test_l1_equiv.py    — per-component L1 alignment, **fp32** mode.
    tests/test_gradient_equiv.py — perrow cotangent clip vs inline jax ref,
                                **exact** mode (bit-exact parity, rel_err 0).

bf16 calibration runs on torch (no jax required); jax arrays cross the boundary
via ``np.asarray``. ``assert_close(mode="bf16")`` without an explicit ``tol`` uses
a module-level default calibrated once on a small MLP (see ``default_bf16_tol``).
"""

from __future__ import annotations

from typing import Any

import torch

from .tolerance import (
    TOL,
    calibrate_bf16,
    max_abs,
    max_rel,
    perturb_ulp,
)

__all__ = [
    "assert_close",
    "calibrate_bf16",
    "max_abs",
    "max_rel",
    "perturb_ulp",
    "default_bf16_tol",
    "MODES",
]

MODES = ("exact", "fp32", "bf16")

_default_bf16_tol: float | None = None


def _calibrate_default_bf16() -> float:
    """Calibrate the bf16 threshold on a small MLP once; cache the result."""
    torch.manual_seed(0)
    lin1 = torch.nn.Linear(8, 16)
    lin2 = torch.nn.Linear(16, 4)
    x = torch.randn(32, 8)

    def fn(inp):
        return lin2(torch.relu(lin1(inp)))

    return calibrate_bf16(fn, (x,))["threshold"]


def default_bf16_tol() -> float:
    """Lazy, cached bf16 threshold calibrated on a small MLP (not a magic number)."""
    global _default_bf16_tol
    if _default_bf16_tol is None:
        _default_bf16_tol = _calibrate_default_bf16()
    return _default_bf16_tol


def assert_close(actual: Any, ref: Any, mode: str, *, kind: str = "rel",
                 tol: float | None = None) -> None:
    """Assert ``actual`` matches ``ref`` under the given equivalence mode.

    Args:
        mode: one of ``exact`` / ``fp32`` / ``bf16``.
        kind: ``"rel"`` (max relative error, default) or ``"abs"`` (max abs error).
        tol:  override the mode's tolerance. For ``bf16``, passing ``tol=None``
              uses the calibrated default; pass the output of ``calibrate_bf16``
              for a fn-specific threshold.
    """
    if mode not in MODES:
        raise ValueError(f"unknown equiv mode {mode!r}; expected one of {MODES}")
    if tol is None:
        tol = default_bf16_tol() if mode == "bf16" else TOL[mode]
    metric = max_rel if kind == "rel" else max_abs
    err, where = metric(actual, ref)
    assert err <= tol, (
        f"equiv [{mode}/{kind}] mismatch: {err:.3e} > tol {tol:.3e} at {where}"
    )

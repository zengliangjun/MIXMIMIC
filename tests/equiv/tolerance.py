"""Cross-backend equivalence tolerances + bf16 self-calibration (Phase 4, AC-1).

Three assertion modes (mirrors xmimic ``tests/test_fast_equiv.py``):

  * ``exact``  — bitwise / fp32-ulp level; fixed atol 1e-6.
  * ``fp32``   — same math, different summation order; fixed atol 2e-5.
  * ``bf16``   — as-trained deviation; threshold is *self-calibrated* (not a magic
    constant): ``max(reference's own bf16 error, 2-ulp perturbation chaos floor)``.

The calibration runs on torch tensors so it is available in every environment
(jax not required); jax callers can pass ``np.asarray(...)`` leaves.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

# Fixed tolerances for the two deterministic modes.
TOL = {"exact": 1e-6, "fp32": 2e-5}
# bf16 has no fixed tolerance: it is always produced by calibrate_bf16(). A small
# floor prevents a degenerate zero threshold on constant functions.
_BF16_FLOOR = 1e-3


# --------------------------------------------------------------------------- #
# tree-aware error metrics (ported from xmimic/tests/harness.py::max_rel)
# --------------------------------------------------------------------------- #
def _leaves(x: Any):
    """Flatten a tree of tensors/arrays into a list of (path_str, numpy-f64 array)."""
    out: list[tuple[str, np.ndarray]] = []

    def walk(node, prefix: str):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{prefix}.{k}" if prefix else str(k))
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                walk(v, f"{prefix}[{i}]")
        else:
            arr = _to_np(node)
            out.append((prefix or "<root>", arr))

    walk(x, "")
    return out


def _to_np(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().to(torch.float64).numpy()
    return np.asarray(x, dtype=np.float64)


def max_rel(a: Any, b: Any, floor: float = 1e-30) -> tuple[float, str | None]:
    """Worst-leaf relative error ``max|a-b| / max(max|a|, floor)`` + its path.

    Mirrors xmimic ``harness.max_rel``; finite-gated so dtype/shape mismatches
    surface as inf rather than silently passing.
    """
    la, lb = _leaves(a), _leaves(b)
    if len(la) != len(lb):
        return float("inf"), f"leaf count {len(la)} vs {len(lb)}"
    worst, where = 0.0, None
    for (pa, x), (pb, y) in zip(la, lb):
        if x.shape != y.shape:
            return float("inf"), f"{pa} shape {x.shape} vs {y.shape}"
        if x.size == 0:
            continue
        scale = max(float(np.abs(x).max()), floor)
        same_finite = np.array_equal(np.isfinite(x), np.isfinite(y))
        r = float(np.abs(x - y).max()) / scale
        if not np.isfinite(r):
            r = 0.0 if same_finite else float("inf")
        if r > worst:
            worst, where = r, pa or pb
    return worst, where


def max_abs(a: Any, b: Any) -> tuple[float, str | None]:
    la, lb = _leaves(a), _leaves(b)
    worst, where = 0.0, None
    for (pa, x), (pb, y) in zip(la, lb):
        if x.shape != y.shape:
            return float("inf"), f"{pa} shape {x.shape} vs {y.shape}"
        d = float(np.abs(x - y).max()) if x.size else 0.0
        if d > worst:
            worst, where = d, pa or pb
    return worst, where


# --------------------------------------------------------------------------- #
# 2-ulp perturbation + bf16 self-calibration (ported from xmimic test_fast_equiv)
# --------------------------------------------------------------------------- #
def perturb_ulp(tree: Any, seed: int = 0, ulps: float = 2.0) -> Any:
    """Multiply every float leaf by ``(1 + ulps * 2^-23 * sign(rand))``.

    A last-bits perturbation of the inputs, used to measure the chaos floor of
    an iteration (how much the output moves when the starting point wobbles by
    a couple of fp32 ulps). Ported from xmimic ``test_fast_equiv.perturb_ulp``.
    """
    g = torch.Generator().manual_seed(seed)

    def walk(node):
        if isinstance(node, dict):
            return {k: walk(v) for k, v in node.items()}
        if isinstance(node, (list, tuple)):
            return type(node)(walk(v) for v in node)
        if isinstance(node, torch.Tensor) and node.is_floating_point():
            sign = torch.sign(torch.randn(node.shape, generator=g, dtype=node.dtype, device=node.device))
            return node * (1.0 + ulps * (2.0 ** -23) * sign)
        if isinstance(node, np.ndarray) and np.issubdtype(node.dtype, np.floating):
            t = torch.as_tensor(node)
            sign = torch.sign(torch.randn(t.shape, generator=g, dtype=t.dtype))
            return (t * (1.0 + ulps * (2.0 ** -23) * sign)).numpy()
        return node

    return walk(tree)


def _run_bf16(fn: Callable, args: tuple, kwargs: dict) -> Any:
    """Run ``fn`` under torch autocast(bfloat16) on the input device."""
    device = "cuda" if any(isinstance(x, torch.Tensor) and x.is_cuda for x in _flat_tensors(args)) else "cpu"
    with torch.autocast(device_type=device, dtype=torch.bfloat16):
        return fn(*args, **kwargs)


def _flat_tensors(x: Any):
    out: list[torch.Tensor] = []

    def walk(n):
        if isinstance(n, dict):
            for v in n.values():
                walk(v)
        elif isinstance(n, (list, tuple)):
            for v in n:
                walk(v)
        elif isinstance(n, torch.Tensor):
            out.append(n)

    walk(x)
    return out


def calibrate_bf16(fn: Callable, args: tuple = (), kwargs: dict | None = None,
                   seed: int = 0) -> dict:
    """Measure the bf16 tolerance for ``fn``.

    Returns ``{"own_bf16_err", "chaos_floor", "threshold"}`` where
    ``threshold = max(own_bf16_err, chaos_floor, _BF16_FLOOR)``:

      * ``own_bf16_err`` — relative error of ``fn`` run in bf16 autocast vs fp32
        (the reference's own bf16 rounding error).
      * ``chaos_floor`` — relative error of ``fn(perturb_ulp(args, 2 ulp))`` vs
        ``fn(args)`` (how much the output wobbles under a last-bits input nudge).

    The threshold is therefore a *measured* quantity, not a magic constant — any
    genuine algorithmic divergence will exceed it by orders of magnitude.
    """
    kwargs = kwargs or {}
    fp32_out = fn(*args, **kwargs)
    bf16_out = _run_bf16(fn, args, kwargs)
    own_bf16_err, _ = max_rel(fp32_out, bf16_out)

    perturbed = perturb_ulp(args, seed=seed, ulps=2.0)
    chaos_out = fn(*perturbed, **kwargs)
    chaos_floor, _ = max_rel(fp32_out, chaos_out)

    threshold = float(max(own_bf16_err, chaos_floor, _BF16_FLOOR))
    return {"own_bf16_err": float(own_bf16_err),
            "chaos_floor": float(chaos_floor),
            "threshold": threshold}

"""Phase 1b-3 (AC-8 / G5): jax ported components vs torch-eager, identical inputs.

The jax backend's math lives in ``tasks.tracking.rl.jax_components`` — a verbatim port
of xmimic's ``rot.py`` / ``nets.py`` / ``fast_nets.py`` with the bf16 casts forced to
fp32 (``BF16 = jnp.float32``) so the math is directly torch-comparable. This file
compares each component group against MIXMIMIC's torch-eager equivalents with the *same*
fp32 inputs and weights, asserting agreement to fp32 rounding — the cross-backend
numerical-equivalence baseline (NFR-1 / AC-8), modeled on
``xmimic/tests/test_fast_equiv.py``.

Measured worst-case max-abs diffs (CPU, fp32, this environment):
    so3_exp        2.98e-08
    mat_to_quat    1.19e-07
    layer_norm     9.54e-07
    mlp (no LN)    2.98e-08
    mlp (with LN)  5.96e-08
    rn mean        1.49e-08
    rn var         1.19e-07

All far below the 1e-5 assertion threshold; a genuine algorithmic divergence would
exceed it by orders of magnitude. Each test runs its torch construction/forward under a
local ``with torch.no_grad():`` (newer PyTorch rejects in-place ``copy_`` on leaf
params while grad is enabled) — the context manager restores grad mode on exit, so this
file never flips global grad state and cannot leak into other tests (NFR-3). jax outputs
are read-only, so arrays crossing the jax->torch boundary pass through ``.copy()``.
"""

from __future__ import annotations

import importlib.util
import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # force CPU; set before any jax import

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("jax") is None, reason="jax required for jax-vs-torch equivalence"
)

import jax
import jax.numpy as jnp

from tasks.tracking.rl import jax_components as jc
from mimicore import rotations as trots
from mimicore.running_norm import RunningNorm

_ATOL = 1e-5  # fp32 rounding margin; measured worst = 9.54e-07 (layer_norm)


def _maxabs(a, b) -> float:
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())


def _np(t) -> np.ndarray:
    """torch tensor -> writable numpy."""
    return t.detach().numpy()


def _torch_mlp(sizes, layers, with_ln: bool) -> torch.nn.Sequential:
    modules = []
    for i, (inp, out) in enumerate(zip(sizes[:-1], sizes[1:])):
        lin = torch.nn.Linear(inp, out)
        # jax stores weights as (in, out); torch nn.Linear.weight is (out, in) -> transpose
        lin.weight.copy_(torch.from_numpy(np.asarray(layers[i]["w"]).T.copy()))
        lin.bias.copy_(torch.from_numpy(np.asarray(layers[i]["b"]).copy()))
        modules.append(lin)
        if i < len(sizes) - 2:
            if with_ln:
                ln = torch.nn.LayerNorm(out, eps=1e-5)
                ln.weight.copy_(torch.from_numpy(np.asarray(layers[i]["ln_g"]).copy()))
                ln.bias.copy_(torch.from_numpy(np.asarray(layers[i]["ln_b"]).copy()))
                modules.append(ln)
            modules.append(torch.nn.SiLU())
    return torch.nn.Sequential(*modules)


def test_jax_rotations_match_torch():
    rng = np.random.default_rng(0)
    v = (rng.standard_normal((16, 3)) * 0.5).astype(np.float32)
    v[0] = 0.0  # exercise the small-angle branch
    with torch.no_grad():
        # so3_exp
        j_R = np.asarray(jc.so3_exp(jnp.asarray(v)))
        t_R = _np(trots.so3_exp(torch.from_numpy(v.copy())))
        assert _maxabs(j_R, t_R) <= _ATOL
        # mat_to_quat — feed each framework its own so3_exp output (jax arrays are read-only)
        j_q = np.asarray(jc.mat_to_quat(jnp.asarray(j_R.copy())))
        t_q = _np(trots.mat_to_quat(torch.from_numpy(t_R.copy())))
        assert _maxabs(j_q, t_q) <= _ATOL


def test_jax_layer_norm_match_torch():
    rng = np.random.default_rng(1)
    dim = 512
    h = (3.0 * rng.standard_normal((256, dim)) + 0.5).astype(np.float32)
    g = (1.0 + 0.1 * rng.standard_normal((dim,))).astype(np.float32)
    b = (0.1 * rng.standard_normal((dim,))).astype(np.float32)
    with torch.no_grad():
        j_l = np.asarray(jc.layer_norm(jnp.asarray(h), jnp.asarray(g), jnp.asarray(b)))
        ln = torch.nn.LayerNorm(dim, eps=1e-5)
        ln.weight.copy_(torch.from_numpy(g.copy()))
        ln.bias.copy_(torch.from_numpy(b.copy()))
        t_l = _np(ln(torch.from_numpy(h.copy())))
        assert _maxabs(j_l, t_l) <= _ATOL


def test_jax_mlp_no_ln_match_torch():
    rng = np.random.default_rng(2)
    key = jax.random.PRNGKey(7)
    sizes = [16, 32, 8]
    x = rng.standard_normal((4, 16)).astype(np.float32)
    with torch.no_grad():
        layers = jc.mlp_init(key, sizes, layer_norm=False)
        j_out = np.asarray(jc.mlp_apply(layers, jnp.asarray(x), jax.nn.silu))
        t_out = _np(_torch_mlp(sizes, layers, with_ln=False)(torch.from_numpy(x.copy())))
        assert _maxabs(j_out, t_out) <= _ATOL


def test_jax_mlp_with_ln_match_torch():
    rng = np.random.default_rng(2)
    key = jax.random.PRNGKey(7)
    sizes = [16, 32, 8]
    x = rng.standard_normal((4, 16)).astype(np.float32)
    with torch.no_grad():
        layers = jc.mlp_init(key, sizes, layer_norm=True)
        j_out = np.asarray(jc.mlp_apply(layers, jnp.asarray(x), jax.nn.silu))
        t_out = _np(_torch_mlp(sizes, layers, with_ln=True)(torch.from_numpy(x.copy())))
        assert _maxabs(j_out, t_out) <= _ATOL


def test_jax_running_norm_match_torch():
    rng = np.random.default_rng(3)
    dim = 4
    X = rng.standard_normal((100, dim)).astype(np.float32)
    with torch.no_grad():
        st = jc.rn_init(dim)
        st = jc.rn_update(st, jnp.asarray(X))
        rn = RunningNorm(dim, no_sync=True)
        rn.update(torch.from_numpy(X.copy()))
        assert _maxabs(st["mean"], rn.mean.numpy()) <= _ATOL
        assert _maxabs(st["var"], rn.var.numpy()) <= _ATOL
        assert float(st["count"]) == float(rn.count)

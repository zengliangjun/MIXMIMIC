"""AC-4 (NFR-2): clip_rows_to_median torch impl vs NablaMimic jax reference.

The reference is an inline ``jax.custom_vjp`` port of
``NablaMimic/src/nablamimic/nets.py`` L114-141 (the backward that clips each
row's cotangent norm to ``kappa * median(live rows)``). Same input / kappa /
dtype → forward output is ``torch.equal``-identity and the backward-cotangent
norms agree within 1e-5 relative error. Also checks ``action_target`` against a
hand-computed numpy target (train.py L502-531 core).
"""

from __future__ import annotations

import os

# jax picks its platform on first import; pin to cpu for a deterministic,
# device-independent reference (the math is identical on gpu too).
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import importlib.util

import numpy as np
import pytest
import torch

from tasks.tracking.gradients.perrow_clip_target import (
    action_target,
    clip_rows_to_median,
    row_clip_scale,
)

_jax_ok = importlib.util.find_spec("jax") is not None
pytestmark = pytest.mark.skipif(not _jax_ok, reason="jax not installed (AC-4 reference)")


def _jax_clip_reference(kappa):
    import jax
    import jax.numpy as jnp

    @jax.custom_vjp
    def ident(x):
        return x

    def fwd(x):
        return x, None

    def bwd(_, g):
        nrm = jnp.sqrt(jnp.sum(g ** 2, -1))
        live = nrm > 0
        thr = kappa * jnp.nanmedian(jnp.where(live, nrm, jnp.nan))
        thr = jnp.where(jnp.isfinite(thr), thr, jnp.inf)
        s = jnp.minimum(1.0, thr / (nrm + 1e-30))
        return (g * s[:, None],)

    ident.defvjp(fwd, bwd)
    return ident


_CASES = {
    "random": (np.random.default_rng(0).standard_normal((16, 6)), 3.0),
    "outlier": (np.concatenate([
        np.random.default_rng(0).standard_normal((15, 6)),
        np.random.default_rng(0).standard_normal((1, 6)) * 50,
    ]), 3.0),
    # some rows exactly zero → must not pull the live median down (train.py L505)
    "dead_rows": (np.r_[np.zeros((4, 6)), np.random.default_rng(0).standard_normal((12, 6))], 2.0),
    "all_zero": (np.zeros((8, 6)), 3.0),
    "single_row": (np.random.default_rng(0).standard_normal((1, 6)), 3.0),
    "even_count": (np.random.default_rng(0).standard_normal((4, 6)), 1.5),
}


@pytest.mark.parametrize("name", list(_CASES))
def test_clip_rows_to_median_backward_parity(name):
    g_np, kappa = _CASES[name]
    # torch path: y = clip(x, kappa); y.backward(g_upstream) → x.grad is clipped g
    g = torch.tensor(g_np, dtype=torch.float32)
    x = torch.zeros_like(g, requires_grad=True)
    y = clip_rows_to_median(x, kappa)
    assert torch.equal(y, x), "forward pass must be identity (nets.py L124)"
    y.backward(g)
    torch_out = x.grad.detach().numpy()

    import jax
    import jax.numpy as jnp

    xj = jnp.array(np.zeros_like(g_np), dtype=jnp.float32)
    gj = jnp.array(g_np, dtype=jnp.float32)
    yj, vjp = jax.vjp(lambda z: _jax_clip_reference(kappa)(z), xj)
    jax_out = np.asarray(vjp(gj)[0])

    assert np.allclose(np.asarray(yj), np.zeros_like(g_np), atol=0.0)  # fwd identity
    tn = np.linalg.norm(torch_out)
    jn = np.linalg.norm(jax_out)
    rel = abs(tn - jn) / max(jn, 1e-30)
    max_abs = np.abs(torch_out - jax_out).max()
    assert rel <= 1e-5, f"[{name}] backward norm rel err {rel:.2e} > 1e-5"
    assert max_abs <= 1e-4, f"[{name}] max abs diff {max_abs:.2e} too large"


def test_kappa_none_is_identity_no_clip():
    g_np = np.random.default_rng(1).standard_normal((8, 6))
    g = torch.tensor(g_np, dtype=torch.float32)
    x = torch.zeros_like(g, requires_grad=True)
    y = clip_rows_to_median(x, None)
    assert torch.equal(y, x)
    y.backward(g)
    # kappa=None → no clipping at all: cotangent passes through unchanged.
    assert torch.equal(x.grad, g)


def test_row_clip_scale_hand_computed():
    # nrms [5, 0, 10, 0]; live = [T, F, T, F]; median(live nrms) = 7.5; kappa=1 → thr=7.5
    g = torch.tensor([[3.0, 4.0], [0.0, 0.0], [6.0, 8.0], [0.0, 0.0]])
    s, live = row_clip_scale(g, 1.0)
    assert live.tolist() == [True, False, True, False]
    # row0: min(1, 7.5/5)=1.0 (not clipped); row2: min(1, 7.5/10)=0.75 (clipped)
    assert abs(s[0].item() - 1.0) < 1e-6
    assert abs(s[2].item() - 0.75) < 1e-6


def test_action_target_matches_hand_computed():
    a = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    g = torch.tensor([[1.0, 0.0], [0.0, 2.0]])  # nrms [1, 2]; all live
    action_scale = torch.tensor([1.0, 1.0])
    tgt = action_target(a, g, None, 0.03, action_scale)
    # ss = sum(g^2 * s^2) = 1 + 4 = 5; cnt = max(2,1)*2 = 4; eta = 0.03/sqrt(5/4 + 1e-30)
    eta = 0.03 / np.sqrt(5.0 / 4.0 + 1e-30)
    ref = a.numpy() + eta * g.numpy()
    assert np.allclose(tgt.numpy(), ref, atol=1e-5)

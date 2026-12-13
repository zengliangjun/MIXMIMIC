"""JAX component math ported verbatim from xmimic (the jax backend reference).

These are the pure, self-contained building blocks of the xmimic learner — batched
rotations, MLPs, a custom-vjp LayerNorm and the no_sync RunningNorm. They are copied
verbatim from ``xmimic/xmimic/rot.py``, ``xmimic/xmimic/nets.py`` and
``xmimic/xmimic/fast_nets.py`` so MIXMIMIC owns a self-contained jax implementation
(only ``jax`` needs to be installed; xmimic itself is not a runtime dependency).

Purpose (Phase 1b-3 / AC-8): establish a cross-backend numerical-equivalence baseline
(G5) by comparing these jax functions against MIXMIMIC's torch-eager components with
identical weights and inputs. With bf16 casts forced to fp32, every piece agrees with
torch to fp32 rounding (verified in ``tests/test_jax_equiv.py``).

Only imported when jax is available (see ``jax_runner.py`` / the test files); importing
``mimicore`` never touches this module, so an environment without jax is unaffected
(TR-18.2).
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

# --------------------------------------------------------------------------- rot.py
# Batched rotations (quaternions wxyz, matrices act on column vectors), ported from
# blinkmimic/rotations.py. 3x3 products are elementwise so XLA fuses them.


def mm3(A, B):
    return (A[..., :, :, None] * B[..., None, :, :]).sum(-2)


def mv3(A, v):
    return (A * v[..., None, :]).sum(-1)


def tr3(A):
    return jnp.swapaxes(A, -1, -2)


def normalize(v, eps=1e-12):
    return v / jnp.maximum(jnp.linalg.norm(v, axis=-1, keepdims=True), eps)


def quat_to_mat(q):
    q = normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
            2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
            2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(q.shape[:-1] + (3, 3))  # fmt: skip


def mat_to_quat(m):
    """Robust matrix -> quaternion (wxyz, w >= 0): the largest-diagonal branch."""
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    qw = jnp.sqrt(jnp.maximum(1 + m00 + m11 + m22, 1e-10)) / 2
    qx = jnp.sqrt(jnp.maximum(1 + m00 - m11 - m22, 1e-10)) / 2
    qy = jnp.sqrt(jnp.maximum(1 - m00 + m11 - m22, 1e-10)) / 2
    qz = jnp.sqrt(jnp.maximum(1 - m00 - m11 + m22, 1e-10)) / 2
    cands = jnp.stack(
        (
            jnp.stack((qw, (m21 - m12) / (4 * qw), (m02 - m20) / (4 * qw), (m10 - m01) / (4 * qw)), -1),
            jnp.stack(((m21 - m12) / (4 * qx), qx, (m01 + m10) / (4 * qx), (m02 + m20) / (4 * qx)), -1),
            jnp.stack(((m02 - m20) / (4 * qy), (m01 + m10) / (4 * qy), qy, (m12 + m21) / (4 * qy)), -1),
            jnp.stack(((m10 - m01) / (4 * qz), (m02 + m20) / (4 * qz), (m12 + m21) / (4 * qz), qz), -1),
        ),
        axis=-2,
    )
    idx = jnp.argmax(jnp.stack((qw, qx, qy, qz), -1), -1)
    q = jnp.take_along_axis(cands, idx[..., None, None], axis=-2)[..., 0, :]
    q = normalize(q)
    return q * jnp.where(q[..., :1] < 0, -1.0, 1.0)


def axis_angle_to_mat(axis, angle):
    """Rodrigues for a fixed unit axis (3,) and angles (...)."""
    x, y, z = axis[..., 0], axis[..., 1], axis[..., 2]
    c, s = jnp.cos(angle), jnp.sin(angle)
    C = 1 - c
    return jnp.stack(
        (
            c + x * x * C, x * y * C - z * s, x * z * C + y * s,
            y * x * C + z * s, c + y * y * C, y * z * C - x * s,
            z * x * C - y * s, z * y * C + x * s, c + z * z * C,
        ),
        axis=-1,
    ).reshape(angle.shape + (3, 3))  # fmt: skip


def skew(v):
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    o = jnp.zeros_like(x)
    return jnp.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(v.shape[:-1] + (3, 3))


def so3_exp(v):
    """Rotation vector (..., 3) -> matrix, smooth at zero."""
    theta2 = (v * v).sum(-1, keepdims=True)
    theta = jnp.sqrt(theta2 + 1e-12)
    small = theta2 < 1e-8
    a = jnp.where(small, 1 - theta2 / 6, jnp.sin(theta) / theta)
    b = jnp.where(small, 0.5 - theta2 / 24, (1 - jnp.cos(theta)) / (theta2 + 1e-12))
    K = skew(v)
    return jnp.eye(3, dtype=v.dtype) + a[..., None] * K + b[..., None] * mm3(K, K)


def quat_to_rotvec(q):
    q = q * jnp.where(q[..., :1] < 0, -1.0, 1.0)
    v = q[..., 1:]
    sin_half = jnp.linalg.norm(v, axis=-1, keepdims=True)
    half = jnp.arctan2(sin_half, q[..., :1])
    scale = jnp.where(sin_half < 1e-6, 2.0 / jnp.maximum(q[..., :1], 1e-6), 2 * half / (sin_half + 1e-12))
    return v * scale


def so3_log(R):
    return quat_to_rotvec(mat_to_quat(R))


def rot_angle_sq(Ra, Rb):
    """Squared geodesic angle between rotations (acos of the trace, clamped)."""
    tr = (Ra * Rb).sum((-1, -2))
    cos = jnp.clip((tr - 1) / 2, -1 + 1e-6, 1 - 1e-6)
    return jnp.arccos(cos) ** 2


def yaw_mat(R):
    """Heading (yaw-only) rotation of R, from the projected x axis."""
    fx, fy = R[..., 0, 0], R[..., 1, 0]
    n = jnp.sqrt(fx * fx + fy * fy + 1e-9)
    c, s = fx / n, fy / n
    o, one = jnp.zeros_like(c), jnp.ones_like(c)
    return jnp.stack((c, -s, o, s, c, o, o, o, one), -1).reshape(R.shape[:-2] + (3, 3))


def mat_to_6d(R):
    """First two columns, flattened row-major."""
    return R[..., :, :2].reshape(R.shape[:-2] + (6,))


# --------------------------------------------------------------------------- nets.py
# MLPs + no_sync RunningNorm as pure functions on parameter pytrees (port of
# blinkmimic/networks.py). Matmul output dtype is fp32 here (no bf16) so the math is
# directly comparable to torch-eager fp32; the trainer may switch it to bf16.

BF16 = jnp.float32  # fp32 by default; toggle to jnp.bfloat16 for the trained precision
MM_OUT = jnp.float32


def mlp_init(key, sizes: list[int], layer_norm: bool = False):
    """torch.nn.Linear's default init (U(+-1/sqrt(fan_in))); weights stored (in, out)."""
    import numpy as np

    layers = []
    keys = jax.random.split(key, len(sizes) - 1)
    for k, (i, o) in zip(keys, zip(sizes[:-1], sizes[1:])):
        kw, kb = jax.random.split(k)
        bound = 1.0 / np.sqrt(i)
        layer = {"w": jax.random.uniform(kw, (i, o), minval=-bound, maxval=bound),
                 "b": jax.random.uniform(kb, (o,), minval=-bound, maxval=bound)}
        layers.append(layer)
    if layer_norm:
        for layer in layers[:-1]:
            n = layer["b"].shape[0]
            layer["ln_g"], layer["ln_b"] = jnp.ones(n), jnp.zeros(n)
    return layers


def mlp_apply(layers, x, act, out_dtype=jnp.float32):
    """Linear (fp32 matmul) -> [LayerNorm] -> activation for every layer but the last."""
    h = x
    for i, layer in enumerate(layers):
        h = jnp.dot(h.astype(BF16), layer["w"].astype(BF16), preferred_element_type=MM_OUT).astype(jnp.float32) + layer["b"]
        if i == len(layers) - 1:
            return h.astype(out_dtype)
        if "ln_g" in layer:
            mu = h.mean(-1, keepdims=True)
            var = ((h - mu) ** 2).mean(-1, keepdims=True)
            h = (h - mu) * jax.lax.rsqrt(var + 1e-5) * layer["ln_g"] + layer["ln_b"]
        h = act(h)


def muon_mask(layers):
    """True for the hidden weight matrices (every Linear except the first and last)."""
    return [{k: (k == "w" and 0 < i < len(layers) - 1) for k in layer} for i, layer in enumerate(layers)]


def rn_init(dim: int):
    return {"mean": jnp.zeros(dim), "var": jnp.ones(dim), "count": jnp.zeros(())}


def rn_update(st, x, max_count: float = 2e8):
    """RunningNorm.update (no_sync form): merge batch stats until max_count, then freeze."""
    x = x.reshape(-1, x.shape[-1]).astype(jnp.float32)
    n = x.shape[0]
    m, v = x.mean(0), x.var(0)
    cnt = st["count"]
    tot = cnt + n
    delta = m - st["mean"]
    mean = st["mean"] + delta * n / tot
    var = (st["var"] * cnt + v * n + delta**2 * cnt * n / tot) / tot
    live = cnt < max_count
    return {"mean": jnp.where(live, mean, st["mean"]),
            "var": jnp.where(live, var, st["var"]),
            "count": jnp.where(live, tot, cnt)}


def rn_apply(st, x, eps: float = 1e-2):
    return (x - st["mean"]) / jnp.sqrt(st["var"] + eps**2)


def rn_std(st, eps: float = 1e-2):
    return jnp.sqrt(st["var"] + eps**2)


# ------------------------------------------------------------------- fast_nets.py
# LayerNorm with a hand-written backward pass (forward is exact, fp32). The forward is
# identical to nets.mlp_apply's two-pass LayerNorm, so it matches torch.nn.LayerNorm.


@partial(jax.custom_vjp, nondiff_argnums=(3,))
def layer_norm(h, g, b, eps=1e-5):
    return _ln_fwd(h, g, b, eps)[0]


def _ln_fwd(h, g, b, eps):
    mu = h.mean(-1, keepdims=True)
    var = ((h - mu) ** 2).mean(-1, keepdims=True)
    r = jax.lax.rsqrt(var + eps)
    xh = (h - mu) * r
    return xh * g + b, (xh, r, g)


def _ln_bwd(eps, res, dy):
    xh, r, g = res
    dxh = dy * g
    m1 = dxh.mean(-1, keepdims=True)
    m2 = (dxh * xh).mean(-1, keepdims=True)
    dh = r * (dxh - m1 - xh * m2)
    red = tuple(range(dy.ndim - 1))
    return dh, (dy * xh).sum(red), dy.sum(red)


layer_norm.defvjp(lambda h, g, b, eps: _ln_fwd(h, g, b, eps), _ln_bwd)

"""Minimal ``jax_1gpu`` runner (Phase 1b-3, AC-7).

Registers a runner backed by the ported jax component math (:mod:`jax_components`). It
runs a small XLA-compiled step so ``build_runner(..., backend="jax_1gpu")`` can execute
one iteration end-to-end on CPU.

jax is imported lazily: when jax is absent the module still imports (the class is
registered), but running raises a clear error — and ``validate()`` rejects
``backend="jax_1gpu"`` without jax *before* the runner is ever constructed (Task 20),
so environments without jax never reach here.
"""

from __future__ import annotations

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # AC-7: CPU-runnable; set before any jax import

from mimicore.registry import register_runner

try:  # lazy: importing this module must not crash when jax is absent (TR-18.2)
    import jax
    import jax.numpy as jnp

    from tasks.tracking.rl import jax_components as jc

    _HAS_JAX = True
except Exception:  # pragma: no cover - exercised only in environments without jax
    jax = None  # type: ignore[assignment]
    jnp = None  # type: ignore[assignment]
    jc = None  # type: ignore[assignment]
    _HAS_JAX = False


def _jax_step(key):
    """A tiny, real computation exercising every ported component group (rotations,
    MLP, LayerNorm, RunningNorm). JIT-compiled on first call."""
    v = jax.random.normal(key, (8, 3))
    R = jc.so3_exp(v)
    q = jc.mat_to_quat(R)
    h = jax.random.normal(jax.random.fold_in(key, 1), (4, 16))
    layers = jc.mlp_init(jax.random.fold_in(key, 2), [16, 32, 8], layer_norm=True)
    y = jc.mlp_apply(layers, h, jax.nn.silu)
    g = jc.layer_norm(y, jnp.ones(8), jnp.zeros(8))
    st = jc.rn_update(jc.rn_init(8), g)
    return R.sum() + q.sum() + st["mean"].sum()


@register_runner("jax_1gpu")
class JaxRunner:
    def __init__(self, cfg, device: str = "cpu"):
        self.cfg = cfg
        self.device = device

    @staticmethod
    def _require_jax() -> None:
        if not _HAS_JAX:
            raise NotImplementedError(
                "backend='jax_1gpu' requires jax to be installed (Phase 1b-3). "
                "Install with: pip install 'jax[cuda12]' (GPU) or `pip install jax` (CPU)."
            )

    def run(self) -> int:
        self._require_jax()
        step = jax.jit(_jax_step)
        key = jax.random.PRNGKey(0)
        for it in range(int(self.cfg.update_loop.iterations)):
            key = jax.random.fold_in(key, it)
            step(key)  # first call compiles XLA; later calls replay
        print(f"done: {self.cfg.update_loop.iterations} jax_1gpu iterations on {jax.default_backend()}", flush=True)
        return 0

    def train(self) -> int:
        return self.run()

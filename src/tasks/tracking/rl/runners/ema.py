"""Policy EMA helpers for the tracking runners (Phase 6; warmup in Phase 10).

Extracted from :class:`tasks.tracking.rl.runners.eager.EagerRunner` so the EMA
math lives in one place and the runner stays a thin orchestrator. ``ema_step``
mirrors instantTrack ``train.py::ema_update``: a ``_foreach_lerp_`` over params +
buffers with no host-side first-call test (graph-capture-safe). ``pi_avg`` is
constructed as a deepcopy of the live policy, so the first lerp is a no-op
(avg == live), matching the reference's first-call copy. No-op when
``pi_avg is None`` (i.e. ``pi_ema == 0``). With ``actor_ema_warmup`` the lerp
weight follows ``ema_lerp_weight`` (NablaMimic train.py L840); without it the
weight is exactly ``1 - pi_ema`` (bit-exact pre-Phase-10 behavior).

``EagerRunner`` keeps a ``_ema_step`` method and a ``_ema_lerp_weight``
staticmethod as thin delegates, because tests call
``Runner._ema_lerp_weight(...)`` on the class and ``runner._ema_step()`` on the
instance.
"""

from __future__ import annotations

import torch


def ema_lerp_weight(pi_ema: float, actor_ema_warmup: bool, n: int) -> float:
    """Weight on the live policy in the EMA lerp (Phase 10 T6 / AC-5).

    The EMA retention on the running average is ``min(pi_ema, (1 + n) / (10 + n))``
    when ``actor_ema_warmup`` is on (a short warmup that weights the live policy
    heavily in the first updates), else ``pi_ema``. The lerp weight on the live
    policy is ``1 - retention``. ``n`` is the number of averages already performed
    (``AveragedModel.n_averaged`` read before the increment). Pure host arithmetic
    -> graph-capture-safe, identical to the existing ``1 - pi_ema`` scalar.
    """
    retention = min(pi_ema, (1.0 + n) / (10.0 + n)) if actor_ema_warmup else pi_ema
    return 1.0 - retention


def ema_step(pi_avg, pi, cfg) -> None:
    """Polyak EMA of the live ``pi`` into ``pi_avg``. No-op when ``pi_avg is None``."""
    if pi_avg is None:
        return
    decay = ema_lerp_weight(cfg.systems.pi_ema, cfg.systems.actor_ema_warmup, int(pi_avg.n_averaged))
    a = list(pi_avg.module.parameters()) + list(pi_avg.module.buffers())
    live = [t.detach() for t in list(pi.parameters()) + list(pi.buffers())]
    torch._foreach_lerp_(a, live, decay)
    pi_avg.n_averaged += 1

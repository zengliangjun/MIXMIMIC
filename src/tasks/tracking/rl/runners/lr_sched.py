"""Pure LR-schedule functions for the tracking runners (runner math, no state).

Extracted from :class:`tasks.tracking.rl.runners.eager.EagerRunner` so the
schedule math is independently testable and the runner stays a thin orchestrator.
The functions mirror instantTrack ``train.py`` L1057-1062 (multiplier) and
L1137-1141 (progress trigger) exactly. ``EagerRunner`` keeps one-line delegating
methods so ``EagerRunner._pi_mult(holder, it)`` — the duck-typed test surface in
``tests/test_lr_schedule.py``, where ``holder`` only exposes ``cfg`` +
``decay_at`` — keeps working unchanged. ``decay_at`` itself stays on the runner
so the checkpoint save/load (``checkpoint.py`` reads ``runner.decay_at`` by name)
is untouched.
"""

from __future__ import annotations

import math


def lr_at(cfg, it: int) -> float:
    if it >= cfg.lr_schedule.lr_decay_iters:
        return cfg.optimizer.lr * 0.03
    return cfg.optimizer.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / cfg.lr_schedule.lr_decay_iters)))


def pi_mult(cfg, decay_at, it: int) -> float:
    """Policy-LR multiplier for iteration ``it`` (Phase 6 T4).

    Mirrors instantTrack ``train.py`` L1057-1062 exactly:
      * before the trigger (``decay_at is None``): constant ``pi_lr_mult``;
      * after the trigger: ramps linearly ``pi_lr_mult -> 1`` over
        ``lr_decay_len`` iters;
      * once the ramp ends (and ``pi_anneal_len > 0``): cosine-anneals
        ``1 -> pi_anneal_min`` over ``pi_anneal_len`` iters, then holds.
    Default-off (``decay_at is None``) returns ``pi_lr_mult`` unchanged, bit-exact
    identical to the pre-Phase-6 path.
    """
    pi_mult = cfg.lr_schedule.pi_lr_mult
    if decay_at is None:
        return pi_mult
    pi_mult = cfg.lr_schedule.pi_lr_mult + (1.0 - cfg.lr_schedule.pi_lr_mult) * min(
        1.0, (it - decay_at) / max(cfg.lr_schedule.lr_decay_len, 1))
    if cfg.lr_schedule.pi_anneal_len > 0 and it >= decay_at + cfg.lr_schedule.lr_decay_len:
        u = min(1.0, (it - decay_at - cfg.lr_schedule.lr_decay_len) / cfg.lr_schedule.pi_anneal_len)
        pi_mult = cfg.lr_schedule.pi_anneal_min + (1.0 - cfg.lr_schedule.pi_anneal_min) * 0.5 * (1 + math.cos(math.pi * u))
    return pi_mult


def arm_lr_decay(cfg, holder, it: int, stats: dict) -> None:
    """Arm the progress-triggered policy-LR ramp (Phase 6 T4).

    Mirrors instantTrack ``train.py`` L1137-1141: fired once per log window from
    the runner's ``run()``. When the window-mean training return reaches
    ``lr_decay_ret`` — or the ``lr_decay_by`` deadline hits — and the trigger has
    not fired yet, set ``holder.decay_at = it + 1`` so ``pi_mult`` starts ramping
    on the next iteration. ``holder`` is any object exposing a writable
    ``decay_at`` (the runner, or the duck-typed test holder). NaN entries
    (emitted by ``--reset_masked`` when an episode has not ended) are skipped,
    matching the reference's ``mean_nn``. No-op when ``lr_decay_ret == 0``.
    """
    c = cfg
    if c.lr_schedule.lr_decay_ret <= 0 or holder.decay_at is not None:
        return
    vals = [float(v) for v in stats.get("ep_ret", []) if float(v) == float(v)]
    mean_ep_ret = float(sum(vals) / max(len(vals), 1))
    deadline = c.lr_schedule.lr_decay_by > 0 and it + 1 >= c.lr_schedule.lr_decay_by
    if mean_ep_ret >= c.lr_schedule.lr_decay_ret or deadline:
        holder.decay_at = it + 1
        why = (f"training return {mean_ep_ret:.3f} >= {c.lr_schedule.lr_decay_ret}"
               if mean_ep_ret >= c.lr_schedule.lr_decay_ret else f"deadline lr_decay_by {c.lr_schedule.lr_decay_by}")
        print(f"--lr_decay_ret: {why} at it {it + 1}: policy LR x{c.lr_schedule.pi_lr_mult} -> x1 "
              f"over {c.lr_schedule.lr_decay_len} its", flush=True)

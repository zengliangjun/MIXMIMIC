"""World-model update step for the tracking runners (Phase 0, refactor-only).

Extracted from :class:`tasks.tracking.rl.runners.eager.EagerRunner` so the
~75 lines of world-model training math (rollout, error, mirroring, optimizer
step) live in one focused component. Behavior is byte-identical to the original
inlined method: this is a pure move, with runner-owned attributes reached through
the back-reference ``self.r`` (the runner holds nets / opts / buffer / cfg).

``EagerRunner`` keeps a thin ``wm_update`` method and a ``_wm_norm_data`` method
as delegates, because:
  * ``CUDAGraphRunner`` wraps ``self.wm_update`` in ``Graphed`` and calls
    ``self._wm_norm_data`` from its overlap path — both must remain bound methods
    on the runner instance;
  * ``EagerRunner.collect`` calls ``self._wm_norm_data``.
``_wm_rollout`` / ``_wm_err`` / ``_mirror_windows`` are internal to the trainer
and have no external callers, so they move here entirely.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mimicore.state import flatten_state, unflatten_state
from tasks.tracking.rl.nets import WorldModel


class WorldModelTrainer:
    """Owns the world-model update body; ``self.r`` is the owning runner."""

    def __init__(self, runner):
        self.r = runner

    def _wm_rollout(self, s, a, a_prev, xi):
        S = unflatten_state(s[:, 0])
        preds = []
        for j in range(self.r.cfg.rollout.wm_window):
            S = self.r.wm.step(S, a[:, j], a_prev[:, j], self.r.normalize_xi(xi[:, j]))
            preds.append(S)
        return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))

    def _wm_err(self, S_hat, s1, mask):
        std = torch.maximum(self.r.wm.inc_norm.std(), self.r.ERR_FLOOR)
        S1 = unflatten_state(s1)
        e = (self.r.wm.state_error(S_hat, S1) / std) ** 2
        e = e.mean(-1)
        return (e * mask).sum() / s1.shape[0], e[:, -1]

    def _wm_norm_data(self, S0, S1, a, a_prev, xi):
        return (self.r.wm.inputs(S0, a, a_prev, self.r.normalize_xi(xi)),
                self.r.wm.targets(S0, S1), WorldModel.increments(S0, S1))

    def _mirror_windows(self, w: dict, n: int) -> dict:
        """Replace the first n windows by their mirror images (states, actions, sim context)."""
        out = dict(w)
        ms = lambda x: flatten_state(self.r.mirror.state(unflatten_state(x)))  # noqa: E731
        for k, fn in (("s", ms), ("s1", ms), ("a", self.r.mirror.joints), ("a_prev", self.r.mirror.joints), ("xi", self.r.mirror.xi)):
            out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
        return out

    def update(self):
        r = self.r
        w = r.buffer.sample_windows(r.cfg.update_loop.wm_batch, r.cfg.rollout.wm_window)
        if r.mirror is not None:
            w = self._mirror_windows(w, int(r.cfg.update_loop.wm_batch * r.cfg.systems.wm_mirror))
        S_hat = self._wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
        loss, e_last = self._wm_err(S_hat, w["s1"], w["mask"])
        r.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(r.wm.parameters(), 1.0)
        r.opt_wm.step()
        m = w["mask"][:, -1]
        return loss.detach() / r.cfg.rollout.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)

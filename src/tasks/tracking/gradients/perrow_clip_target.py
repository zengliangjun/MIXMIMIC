"""``perrow_clip_target`` gradient: NablaMimic's action-target recipe (core math ported).

Faithful port of two pieces of NablaMimic (source lines cited inline):

* ``clip_rows_to_median`` — ``NablaMimic/src/nablamimic/nets.py`` L114-141. An
  identity on the forward pass whose backward clips each row's cotangent norm to
  ``kappa * median(live rows)`` (per-sample clipping that adapts to gradient
  scale). Implemented as a ``torch.autograd.Function`` so it drops into the
  imagined-rollout action path with no other change (spec F3.2 / NFR-2).
* ``action_target`` — ``NablaMimic/src/nablamimic/train.py`` L502-531. Given the
  ascent direction ``g = -dJ/da``, optionally clip it, RMS-normalize the step
  (``eta = delta / sqrt(mean(g^2 * action_scale^2))``) and return
  ``target = a + eta * g``.

The full PODS machinery (ring buffer over past windows, M regression steps that
sample across windows, cosine-annealed delta) is DEFERRED (spec Q2 / §3.2). This
module lands the core math (numerically on-par with the jax reference, AC-4) and
a minimal one-step supervised regression that runs end-to-end and stays finite.
``kappa is None`` disables row clipping; ``at_steps == 0`` degenerates to the
direct BPTT update (spec F3.2).
"""

from __future__ import annotations

import torch

from mimicore.registry import register_gradient


# --------------------------------------------------------------------------- core math
def _nanmedian_np(x: torch.Tensor) -> torch.Tensor:
    """nanmedian matching numpy / jax semantics.

    For an even number of finite values, return the *average* of the two middle
    values (numpy/jax ``nanmedian``). ``torch.nanmedian`` returns the lower of
    the two instead, which would break AC-4's <=1e-5 backward-norm parity, so we
    compute it explicitly. All-NaN -> NaN (then the caller maps thr -> inf).
    """
    xf = x.flatten()
    valid = xf[torch.isfinite(xf)]
    if valid.numel() == 0:
        return torch.full((), float("nan"), device=x.device, dtype=x.dtype)
    sv = torch.sort(valid).values
    n = sv.numel()
    mid = n // 2
    if n % 2 == 1:
        return sv[mid].clone()
    return ((sv[mid - 1] + sv[mid]) / 2.0).clone()


def row_clip_scale(g: torch.Tensor, kappa: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-row scale ``s`` that clips each row's norm to ``kappa * median(live)``.

    Port of ``nets.py`` L130-137 (the ``bwd`` body) / ``train.py`` L505-513.
    Returns ``(s, live)`` where ``s`` has shape ``g.shape[:-1]`` and
    ``live = row_norm > 0``. Dead rows (norm 0) get ``s == 1`` (their gradient
    is zero anyway); an all-dead batch maps ``thr -> inf`` so nothing is clipped.
    """
    nrm = torch.sqrt((g * g).sum(-1))
    live = nrm > 0
    nl = torch.where(live, nrm, torch.full_like(nrm, float("nan")))
    thr = kappa * _nanmedian_np(nl)
    thr = torch.where(torch.isfinite(thr), thr, torch.full_like(thr, float("inf")))
    s = torch.clamp(thr / (nrm + 1e-30), max=1.0)
    return s, live


class _ClipRowsToMedian(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, kappa):
        ctx.kappa = float(kappa)
        return x  # identity on the forward pass (nets.py L124: ident returns x)

    @staticmethod
    def backward(ctx, g):
        # nets.py L130-139: clip the upstream cotangent per row, return g * s[:, None]
        s, _ = row_clip_scale(g, ctx.kappa)
        return g * s.unsqueeze(-1), None  # None = grad w.r.t. kappa (non-tensor arg)


def clip_rows_to_median(x: torch.Tensor, kappa: float | None) -> torch.Tensor:
    """Identity forward; backward clips each row's cotangent norm (nets.py L114-141).

    ``kappa is None`` -> return ``x`` unchanged (degenerate; spec F3.2).
    """
    if kappa is None:
        return x
    return _ClipRowsToMedian.apply(x, float(kappa))


def action_target(a: torch.Tensor, g: torch.Tensor, kappa: float | None,
                  delta: float, action_scale) -> torch.Tensor:
    """RMS-normalized action target (port of ``train.py`` L502-531, core only).

    ``a``, ``g``: ``(..., nu)``; ``g`` is the ascent direction (``-dJ/da``).
    Finite-gates ``g``, optionally clips it per-row, then
    ``eta = delta / sqrt(ss / cnt + 1e-30)`` with
    ``ss = sum(live * g^2 * action_scale^2)`` and
    ``cnt = max(sum(live), 1) * nu`` (single-device: no ``pmean``), returning
    ``target = a + eta * g``. The ring-buffer write / M-step sampling is deferred.
    """
    # train.py L503-504: zero non-finite entries before any norm / median
    g = torch.where(torch.isfinite(g), g, torch.zeros_like(g))
    if kappa is not None:
        s, _ = row_clip_scale(g, kappa)
        g = g * s.unsqueeze(-1)
    s2 = action_scale * action_scale
    nrm = torch.sqrt((g * g).sum(-1))
    live = (nrm > 0).to(g.dtype)
    ss = (live.unsqueeze(-1) * g * g * s2).sum()
    cnt = live.sum().clamp(min=1.0) * g.shape[-1]
    eta = delta / torch.sqrt(ss / cnt + 1e-30)
    return a + eta * g


# --------------------------------------------------------------------------- processor
@register_gradient("perrow_clip_target")
class PerRowClipThenTarget:
    """Action-target gradient recipe: clip dJ/da per-row, build a target, regress.

    ``process`` reads the imagined rollout off ``data`` (``J``, ``As``, ``Hs``,
    ``Gs`` — built by the runner's ``policy_update``), computes the per-step
    ascent direction ``-dJ/da``, turns it into a target with :func:`action_target`,
    and takes supervised regression step(s) on the policy (targets detached, so
    no simulator in the backward pass). Full PODS ring-buffer / cross-window
    M-step sampling is deferred (spec Q2); here each step regresses the *current*
    imagined batch, which is enough to run end-to-end and stay finite.
    """

    def __init__(self, cfg):
        self.cfg = cfg

    def process(self, runner, data) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        J = data["J"]
        if cfg.at_steps == 0:
            # degenerate: pure direct BPTT (spec F3.2) — no clip, no target.
            # Lazy import avoids a package import cycle at module-load time.
            from tasks.tracking.gradients.direct_bptt import direct_bptt_step
            return direct_bptt_step(runner, J)

        As = data["As"]   # list[Tensor (B, nu)] — imagined actions, graph -> pi
        Hs = data["Hs"]   # list[Tensor (B, Hh, obs_dim)] — policy input per step
        Gs = data["Gs"]   # list[Tensor (B, goal_dim)] — policy goal per step
        kappa = cfg.act_cot_clip
        delta = float(cfg.at_delta)
        action_scale = getattr(runner.env, "alpha", None)
        if action_scale is None:
            action_scale = 1.0

        # 1. ascent direction per step: g_t = -d(loss)/da_t, loss = -J.mean().
        #    NOTE: dJ/da is taken unclipped here; the per-row clip is applied to
        #    the *detached* ascent direction inside action_target (via
        #    row_clip_scale). Since the target-building / regression path is
        #    fully detached from the rollout graph, clipping the detached g_t is
        #    mathematically identical to inserting clip_rows_to_median into the
        #    action graph (the autograd.Function in this module) for the purpose
        #    of building the target — both yield target = a + eta * clip(-dJ/da).
        #    clip_rows_to_median is the reference implementation parity-tested
        #    against the jax reference in tests/test_gradient_equiv.py (AC-4).
        loss = -J.mean()
        grads = torch.autograd.grad(loss, As, retain_graph=False, allow_unused=True)

        # 2. per-step targets (detach: the regression must not backprop through the
        #    rollout / simulator — only through the policy head).
        tgt_list, h_list, g_list = [], [], []
        for a_t, h_t, goal_t, grad_t in zip(As, Hs, Gs, grads):
            if grad_t is None:
                continue
            g_t = (-grad_t).detach()
            tgt = action_target(a_t.detach(), g_t, kappa, delta, action_scale).detach()
            tgt_list.append(tgt)
            h_list.append(h_t.detach())
            g_list.append(goal_t.detach())

        if not tgt_list:
            # no live action gradients (e.g. all-zero cotangent): keep the loop
            # alive without a parameter update (finite, no-op).
            return loss.detach(), torch.zeros((), device=J.device)

        tgt_all = torch.cat(tgt_list, 0)
        h_all = torch.cat(h_list, 0)
        goal_all = torch.cat(g_list, 0)
        w_err = action_scale if torch.is_tensor(action_scale) else 1.0

        # 3. supervised regression step(s) on the policy (deferred: cross-window
        #    ring-buffer sampling; we regress the current imagined batch).
        import torch.nn as nn

        reg_loss = loss.detach()  # last-resort reporting value
        gn = torch.zeros((), device=J.device)
        for _ in range(int(cfg.at_steps)):
            runner.opt_pi.zero_grad(set_to_none=True)
            pred = runner.pi(h_all, goal_all)
            reg_loss = ((pred - tgt_all) * w_err).pow(2).mean()
            reg_loss.backward()
            gn = nn.utils.clip_grad_norm_(runner.pi.parameters(), 1.0)
            if cfg.pi_clip_value > 0:
                nn.utils.clip_grad_value_(runner.pi.parameters(), cfg.pi_clip_value)
            if torch.isfinite(gn):
                runner.opt_pi.step()
        return reg_loss.detach(), gn.detach()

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

Phase 10 B2 (AC-9) lands the **full PODS machinery** here: a ring buffer over
the last ``at_kwin`` windows, ``at_steps`` regression minibatch steps that sample
across windows, a dedicated regression Adam (``at_lr``), and a cosine-annealed
delta (``at_delta_floor``) — ported from ``train.py`` L495-559 (lines cited
inline). ``kappa is None`` disables row clipping; ``at_steps == 0`` degenerates
to the direct BPTT update (spec F3.2) and stays byte-exact (NFR-1).
"""

from __future__ import annotations

import math

import torch

from mimicore.registry import register_gradient

# NablaMimic train.py L65: samples per action-target regression minibatch, and
# the epsilon of its dedicated Adam (betas (0.9, 0.95) — train.py L421).
AT_BATCH = 16384
AT_EPS = 1e-8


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


def cosine_delta(delta: float, floor: float, it: int, horizon: int) -> float:
    """Cosine-annealed PODS step (train.py L498-501).

    ``frac = min(it / horizon, 1)``; returns
    ``delta * (floor + (1 - floor) * 0.5 * (1 + cos(pi * frac)))``.
    ``floor >= 1.0`` or ``horizon <= 0`` returns ``delta`` unchanged (off).
    Unit-tested vs a JAX reference in ``tests/test_pods.py`` (NFR-2, fp64).
    """
    if floor >= 1.0 or horizon <= 0:
        return float(delta)
    frac = min(int(it) / int(horizon), 1.0)
    return float(delta) * (floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * frac)))


def action_target(a: torch.Tensor, g: torch.Tensor, kappa: float | None,
                  delta: float, action_scale, return_live: bool = False):
    """RMS-normalized action target (port of ``train.py`` L502-531).

    ``a``, ``g``: ``(..., nu)``; ``g`` is the ascent direction (``-dJ/da``).
    Finite-gates ``g``, optionally clips it per-row, then
    ``eta = delta / sqrt(ss / cnt + 1e-30)`` with
    ``ss = sum(live * g^2 * action_scale^2)`` and
    ``cnt = max(sum(live), 1) * nu`` (single-device: no ``pmean``), returning
    ``target = a + eta * g``. When ``return_live`` is True, also returns the
    per-row live mask ``(row_norm > 0)`` used as the regression sample weight
    ``w`` in the ring buffer (train.py L506 / L534). Default ``return_live=False``
    keeps the scalar-tensor return (AC-4 parity test unaffected).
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
    tgt = a + eta * g
    return (tgt, live) if return_live else tgt


# --------------------------------------------------------------------------- processor
@register_gradient("perrow_clip_target")
class PerRowClipThenTarget:
    """Action-target gradient recipe: clip dJ/da per-row, build targets, regress (AC-9).

    Phase 10 B2 lands the **full PODS machinery** ported from
    ``NablaMimic/src/nablamimic/train.py`` L495-559:

    * a **ring buffer** over the last ``at_kwin`` windows storing
      ``(tgt, hist, goal, w)`` per window (L532-535);
    * ``at_steps`` regression minibatch steps that **sample across windows**
      (``si ~ [0, nfill)``, ``ti ~ [0, HZ)``, ``ei ~ [0, B)``), ``AT_BATCH``
      samples each (L542-546);
    * a **dedicated regression Adam** ``at_opt`` (lr ``at_lr``, betas
      ``(0.9, 0.95)``, eps ``1e-8``) when ``at_lr > 0`` — otherwise ``opt_pi``
      is reused (L421, back-compat);
    * a **cosine-annealed delta** when ``at_delta_floor < 1.0`` (L498-501).

    The target is ``tgt = a_pi + eta * (-dJ/da)`` (RMS-normalized ascent step,
    :func:`action_target`); the regression loss is the live-weighted mean
    squared setpoint error (L537, L548-550). ``at_steps == 0`` degenerates to
    the direct BPTT update (spec F3.2) — every preset with ``at_steps == 0``
    (supermimic / instanttrack / blinkmimic / shac) stays byte-exact (NFR-1),
    and the ring buffer is never allocated (NFR-7 zero-overhead).
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self._kwin = max(int(cfg.action_target.at_kwin), 1)
        self._count = 0        # windows ever pushed (-> slot = count % kwin)
        self._it = 0           # AT-update count (-> cosine anneal fraction)
        self._buf = None       # lazily allocated: dict of (kwin, HZ, B, ...) tensors
        self.at_opt = None     # dedicated regression Adam (at_lr > 0)

    # -- effective delta with optional cosine anneal (train.py L498-501) --------
    def _effective_delta(self) -> float:
        return cosine_delta(float(self.cfg.action_target.at_delta), float(self.cfg.action_target.at_delta_floor),
                            self._it, int(self.cfg.lr_schedule.lr_decay_iters))

    def _ensure_buf(self, HZ: int, B: int, nu: int, h_shape: tuple,
                    goal_dim: int, device, dtype) -> None:
        if self._buf is not None:
            return
        kw = self._kwin
        self._buf = {
            "tgt": torch.zeros((kw, HZ, B, nu), device=device, dtype=dtype),
            "hist": torch.zeros((kw, HZ, B, *h_shape), device=device, dtype=dtype),
            "goal": torch.zeros((kw, HZ, B, goal_dim), device=device, dtype=dtype),
            "w": torch.zeros((kw, HZ, B), device=device, dtype=dtype),
        }

    def process(self, runner, data) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        J = data["J"]
        if cfg.action_target.at_steps == 0:
            # degenerate: pure direct BPTT (spec F3.2) — no clip, no target, no
            # buffer allocation. Byte-exact for the 4 presets that keep
            # at_steps == 0 (NFR-1 / NFR-7). Lazy import avoids a package cycle.
            from tasks.tracking.gradients.direct_bptt import direct_bptt_step
            return direct_bptt_step(runner, J)

        import torch.nn as nn

        As = data["As"]   # list[Tensor (B, nu)] — imagined actions, graph -> pi
        Hs = data["Hs"]   # list[Tensor (B, Hh, obs_dim)] — policy input per step
        Gs = data["Gs"]   # list[Tensor (B, goal_dim)] — policy goal per step
        kappa = cfg.action_target.act_cot_clip
        action_scale = getattr(runner.env, "alpha", None)
        if action_scale is None:
            action_scale = 1.0
        # w_err = env.action_scale (train.py L537); scales the setpoint-radian error
        w_err = action_scale if torch.is_tensor(action_scale) else float(action_scale)

        # 1. ascent direction per step: g_t = -d(loss)/da_t, loss = -J.mean().
        #    The per-row clip is applied to the *detached* ascent direction inside
        #    action_target (via row_clip_scale). clip_rows_to_median is the
        #    reference implementation parity-tested in tests/test_gradient_equiv.py.
        loss = -J.mean()
        grads = torch.autograd.grad(loss, As, retain_graph=False, allow_unused=True)
        delta = self._effective_delta()
        self._it += 1  # cosine anneal advances per AT update (train.py L535)

        # 2. per-step targets + live mask (detach: no simulator in the backward).
        tgt_list, h_list, g_list, w_list = [], [], [], []
        for a_t, h_t, goal_t, grad_t in zip(As, Hs, Gs, grads):
            if grad_t is None:
                continue
            g_t = (-grad_t).detach()
            tgt, live = action_target(a_t.detach(), g_t, kappa, delta, w_err, return_live=True)
            tgt_list.append(tgt.detach())
            h_list.append(h_t.detach())
            g_list.append(goal_t.detach())
            w_list.append(live.detach())

        if not tgt_list:
            # no live action gradients: keep the loop alive without a param update.
            return loss.detach(), torch.zeros((), device=J.device)

        # stack the current window: (HZ, B, ...)
        tgt_cur = torch.stack(tgt_list)
        h_cur = torch.stack(h_list)
        goal_cur = torch.stack(g_list)
        w_cur = torch.stack(w_list)
        HZ, B, nu = tgt_cur.shape

        # 3. push into the ring buffer at slot (count % kwin) (train.py L532-535)
        self._ensure_buf(HZ, B, nu, tuple(h_cur.shape[2:]), goal_cur.shape[-1],
                         tgt_cur.device, tgt_cur.dtype)
        j = self._count % self._kwin
        self._buf["tgt"][j] = tgt_cur
        self._buf["hist"][j] = h_cur
        self._buf["goal"][j] = goal_cur
        self._buf["w"][j] = w_cur
        self._count += 1
        nfill = min(self._count, self._kwin)

        # 4. dedicated regression Adam (at_lr > 0) else reuse opt_pi (train.py L421).
        #    at_opt is NOT in the runner's (opt_wm, opt_pi, opt_v) LR-schedule
        #    tuple (runner.py L733) -> its lr is never overwritten by the runner.
        if float(cfg.action_target.at_lr) > 0.0 and self.at_opt is None:
            self.at_opt = torch.optim.Adam(runner.pi.parameters(), lr=float(cfg.action_target.at_lr),
                                           betas=(0.9, 0.95), eps=AT_EPS)
        opt = self.at_opt if self.at_opt is not None else runner.opt_pi

        # 5. M cross-window minibatch regression steps (train.py L539-558): sample
        #    AT_BATCH triples (window, step, env) across the nfill filled windows.
        buf_t, buf_h, buf_g, buf_w = (self._buf["tgt"], self._buf["hist"],
                                      self._buf["goal"], self._buf["w"])
        reg_loss = loss.detach()  # last-resort reporting value
        gn = torch.zeros((), device=J.device)
        for _ in range(int(cfg.action_target.at_steps)):
            si = torch.randint(0, nfill, (AT_BATCH,), device=J.device)
            ti = torch.randint(0, HZ, (AT_BATCH,), device=J.device)
            ei = torch.randint(0, B, (AT_BATCH,), device=J.device)
            hb = buf_h[si, ti, ei]
            gb = buf_g[si, ti, ei]
            yb = buf_t[si, ti, ei]
            wb = buf_w[si, ti, ei]
            opt.zero_grad(set_to_none=True)
            pred = runner.pi(hb, gb)
            # train.py L548-550: live-weighted mean squared setpoint error
            per = wb * ((pred - yb) * w_err).pow(2).mean(-1)
            reg_loss = per.sum() / wb.sum().clamp(min=1.0)
            reg_loss.backward()
            gn = nn.utils.clip_grad_norm_(runner.pi.parameters(), 1.0)
            if cfg.systems.pi_clip_value > 0:
                nn.utils.clip_grad_value_(runner.pi.parameters(), cfg.systems.pi_clip_value)
            if torch.isfinite(gn):
                opt.step()
        return reg_loss.detach(), gn.detach()

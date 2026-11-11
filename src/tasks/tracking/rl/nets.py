"""World model, policy (motion encoder + shared decoder), and critic (SuperMimic paper Table A.4).

Ported from instantTrack ``networks.py``. The only behavioural changes for Phase 0:

* imports come from :mod:`mimicore` (``state``, ``rotations``, ``running_norm``) instead of
  the local ``mdp`` / ``rotations`` / embedded ``RunningNorm``;
* the module-global ``AMP_DTYPE`` singleton is gone (spec §8.2 #1: no global injection).
  ``run_mlp`` takes an explicit ``amp_dtype``; each network stores its own and forwards it.
  Phase 0 keeps ``amp="none"`` (fp32) so the eager CPU path is deterministic; bf16 autocast
  threading is a Phase-1 refinement.
* ``RunningNorm`` is :class:`mimicore.running_norm.RunningNorm` (``no_sync`` is a constructor
  param, not a class attribute).

Numerics are otherwise byte-identical to the instantTrack reference with
``--amp none --fused_rot False``.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mimicore.running_norm import RunningNorm
from mimicore.rotations import mm3, mv3, so3_exp, so3_log, yaw_mat
from mimicore.state import invariant_features, inv_dim


def mlp(inp: int, hidden: list[int], out: int, act=nn.ELU, layer_norm: bool = False) -> nn.Sequential:
    layers, d = [], inp
    for h in hidden:
        layers.append(nn.Linear(d, h))
        if layer_norm:
            layers.append(nn.LayerNorm(h))
        layers.append(act())
        d = h
    layers.append(nn.Linear(d, out))
    return nn.Sequential(*layers)


def run_mlp(net: nn.Module, x: torch.Tensor, amp_dtype: torch.dtype | None = None) -> torch.Tensor:
    """MLP forward, optionally under autocast (bf16 matmuls only); state integration stays fp32."""
    if amp_dtype is None:
        return net(x)
    with torch.autocast("cuda", dtype=amp_dtype):
        return net(x).float()


class WorldModel(nn.Module):
    """Deterministic dynamics s_{t+1} = f(s_t, a_t, xi) predicting frame-local state increments."""

    def __init__(self, num_j: int, xi_dim: int, use_prev_action: bool = False, hidden=(2048, 2048, 2048),
                 contact_modes: bool = False, structured: bool = False, dt: float = 0.02,
                 amp: torch.dtype | None = None, no_sync: bool = False):  # fmt: skip
        super().__init__()
        self.num_j = num_j
        self.use_prev_action = use_prev_action
        self.contact_modes = contact_modes
        self.structured, self.dt = structured, dt
        self.amp = amp
        self.in_dim = inv_dim(num_j) + num_j * (2 if use_prev_action else 1) + xi_dim
        self.out_dim = 3 + 3 + 3 + 3 + num_j + num_j
        n_out = 4 * self.out_dim + 2 if contact_modes else self.out_dim
        self.net = mlp(self.in_dim, list(hidden), n_out, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim, no_sync=no_sync)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4, no_sync=no_sync)
        self.inc_norm = RunningNorm(self.out_dim, eps=1e-4, no_sync=no_sync)

    def inputs(self, S, a, a_prev, xi_n):
        if self.use_prev_action:
            return torch.cat((invariant_features(S), a, a_prev, xi_n), -1)
        return torch.cat((invariant_features(S), a, xi_n), -1)

    # semi-implicit position drift weight (n=4 substeps -> 0.625); see instantTrack networks.py
    DRIFT_W = 0.625

    def _drift(self, S, v1, w1, qd1):
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        a, b = self.dt * (1 - self.DRIFT_W), self.dt * self.DRIFT_W
        return (mv3(H.transpose(-1, -2), a * v + b * v1), mv3(R.transpose(-1, -2), a * w + b * w1), a * qd + b * qd1)

    def targets(self, S, S1):
        inc = self.increments(S, S1)
        if not self.structured:
            return inc
        J = self.num_j
        dp, dth, dv, dw, dq, dqd = inc.split((3, 3, 3, 3, J, J), -1)
        gp, gth, gq = self._drift(S, S1[2], S1[3], S1[5])
        return torch.cat((dp - gp, dth - gth, dv, dw, dq - gq, dqd), -1)

    @staticmethod
    def increments(S, S1):
        p, R, v, w, q, qd = S
        p1, R1, v1, w1, q1, qd1 = S1
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                mv3(H.transpose(-1, -2), p1 - p),
                so3_log(mm3(Rt, R1)),
                mv3(Rt, v1 - v),
                mv3(Rt, w1 - w),
                q1 - q,
                qd1 - qd,
            ),
            -1,
        )

    def step(self, S, a, a_prev, xi_n):
        return self.step_c(S, a, a_prev, xi_n)[0]

    def step_c(self, S, a, a_prev, xi_n):
        y = run_mlp(self.net, self.in_norm(self.inputs(S, a, a_prev, xi_n)), self.amp)
        logits = None
        if self.contact_modes:
            logits = y[..., -2:]
            cl, cr = torch.sigmoid(logits).unbind(-1)
            mode_w = torch.stack(((1 - cl) * (1 - cr), cl * (1 - cr), (1 - cl) * cr, cl * cr), -1)
            y = (y[..., :-2].unflatten(-1, (4, self.out_dim)) * mode_w.unsqueeze(-1)).sum(-2)
        return self.integrate(S, y * self.out_norm.std() + self.out_norm.mean), logits

    def integrate(self, S, d):
        p, R, v, w, q, qd = S
        H = yaw_mat(R)
        dp, dth, dv, dw, dq, dqd = d.split((3, 3, 3, 3, self.num_j, self.num_j), -1)
        v1 = v + mv3(R, dv)
        w1 = w + mv3(R, dw)
        qd1 = qd + dqd
        if self.structured:
            gp, gth, gq = self._drift(S, v1, w1, qd1)
            dp, dth, dq = dp + gp, dth + gth, dq + gq
        p1 = p + mv3(H, dp)
        R1 = mm3(R, so3_exp(dth))
        return (p1, R1, v1, w1, q + dq, qd1)

    @staticmethod
    def state_error(S_hat, S):
        p, R, v, w, q, qd = S
        ph, Rh, vh, wh, qh, qdh = S_hat
        H = yaw_mat(R)
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (
                mv3(H.transpose(-1, -2), ph - p),
                so3_log(mm3(Rt, Rh)),
                mv3(Rt, vh - v),
                mv3(Rt, wh - w),
                qh - q,
                qdh - qd,
            ),
            -1,
        )


class Policy(nn.Module):
    """a = dec(enc(g), o_{t-Hh+1:t}); deterministic, latent z in R^32 bounded by tanh."""

    def __init__(self, obs_dim: int, goal_dim: int, act_dim: int, hist: int = 10, z_dim: int = 32,
                 enc_hidden=(2048, 1024, 512, 256), dec_hidden=(2048, 1024, 512, 256), ref_skip=None,
                 anchor_to_decoder: bool = False, stochastic: bool = False,
                 amp: torch.dtype | None = None, no_sync: bool = False):  # fmt: skip
        super().__init__()
        self.hist = hist
        self.amp = amp
        self.ref_off = None
        if ref_skip is not None:
            self.ref_off = ref_skip[0]
            self.register_buffer("ref_q0", torch.tensor(ref_skip[1], dtype=torch.float32))
            self.register_buffer("ref_alpha", torch.tensor(ref_skip[2], dtype=torch.float32))
        # Phase 10 B2 / AC-6 (anchor_to_decoder): the goal's last 6 dims
        # (anchor-relative root orientation, NablaMimic env.GOAL_ANCHOR) bypass the
        # encoder + goal_norm and feed the decoder directly. ``anchor_k==0`` →
        # byte-identical to the pre-B2 architecture.
        self.anchor_k = 6 if anchor_to_decoder else 0
        ref_goal_dim = goal_dim - self.anchor_k
        self.enc = mlp(ref_goal_dim, list(enc_hidden), z_dim)
        self.dec = mlp(z_dim + obs_dim * hist + self.anchor_k, list(dec_hidden), act_dim)
        if self.anchor_k:
            # zero marker param (never trained): matches NablaMimic nets.actor_init
            # p["anchor_dec"]; signals the decoder to expect the anchor tail.
            self.anchor_dec = nn.Parameter(torch.zeros(self.anchor_k))
        else:
            self.anchor_dec = None
        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()
        self.obs_norm = RunningNorm(obs_dim, no_sync=no_sync)
        self.goal_norm = RunningNorm(ref_goal_dim, no_sync=no_sync)
        # Phase 10 B2 / AC-8 (PPO): state-independent Gaussian log-std. Present
        # only when the gradient recipe is PPO (``stochastic=True``); absent
        # otherwise so ``pi.parameters()`` — and every optimizer built on it —
        # is byte-identical to the pre-B2 deterministic policy (NFR-7). init 0
        # = log(init_std 1.0), matching NablaMimic ``ppo.py`` L149.
        self.log_std = nn.Parameter(torch.zeros(act_dim)) if stochastic else None

    def forward(self, obs_hist: torch.Tensor, goal: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        o = self.obs_norm(obs_hist).flatten(-2)
        if z is None:
            z = self.encode(goal[..., :-self.anchor_k] if self.anchor_k else goal)
        if self.anchor_k:
            dec_in = torch.cat((z, o, goal[..., -self.anchor_k:]), -1)
        else:
            dec_in = torch.cat((z, o), -1)
        a = run_mlp(self.dec, dec_in, self.amp)
        if self.ref_off is not None:
            q_ref = goal[..., self.ref_off : self.ref_off + a.shape[-1]]
            a = a + (q_ref - self.ref_q0) / self.ref_alpha
        return a

    def encode(self, goal: torch.Tensor) -> torch.Tensor:
        return torch.tanh(run_mlp(self.enc, self.goal_norm(goal), self.amp))

    def update_goal_norm(self, goal: torch.Tensor) -> None:
        """Update the goal running-norm on the encoder-seen (reference) part only.

        With ``anchor_to_decoder`` the tail bypasses the norm, so we feed
        ``goal[..., :-k]``; off → passes ``goal`` through unchanged (byte-identical).
        """
        if self.anchor_k:
            self.goal_norm.update(goal[..., :-self.anchor_k])
        else:
            self.goal_norm.update(goal)


class Critic(nn.Module):
    def __init__(self, in_dim: int, amp: torch.dtype | None = None, no_sync: bool = False):
        super().__init__()
        self.amp = amp
        self.net = mlp(in_dim, [256, 128], 1)
        self.norm = RunningNorm(in_dim, no_sync=no_sync)

    def forward(self, x):
        return run_mlp(self.net, self.norm(x), self.amp).squeeze(-1)


def policy_ref_skip_cfg(spec):
    """Policy(ref_skip=...) tuple for ``--pi_ref_skip`` (None without it)."""
    from mimicore.motion import GOAL_Q_OFFSET

    return (GOAL_Q_OFFSET, spec.default_joint_pos_list(), spec.action_scale_list())

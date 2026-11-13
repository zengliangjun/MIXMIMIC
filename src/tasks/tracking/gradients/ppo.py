"""``ppo`` gradient: NablaMimic's clipped policy-gradient objective (core math ported).

Faithful port of ``NablaMimic/src/nablamimic/ppo.py`` (lines cited inline): the
Gaussian log-prob (L53-54), the GAE reverse scan (L226-235), population-std
advantage normalization (L243), the clipped surrogate (L250-251), the clipped
value loss (L253-254), the entropy bonus (L255) and the rsl_rl adaptive-KL
learning-rate schedule (L266-269). The pure functions below are unit-tested
against an inline JAX reference in ``tests/test_ppo_equiv.py`` (AC-8 / NFR-2,
fp64, <=1e-5).

Applied to MIXMIMIC's **imagined rollout**: the imagined actions ``As`` are the
deterministic policy means (== ``mu_old``); ``rews``/``dones`` and the
rollout-time critic values ``V_old`` are supplied by the runner (gated on
``gradient == "ppo"`` so the default path is untouched). The processor
re-evaluates the policy head and critic over ``critic_epochs x critic_minibatches``
minibatches and updates both ``pi`` and ``critic``; the runner skips its separate
``critic_fit`` when this processor is selected. Opt-in only (no preset uses it)
-> every other algo stays bit-exact (NFR-1 / NFR-7).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from mimicore.registry import register_gradient

# NablaMimic ppo.py defaults (build_parser L83-91): clip 0.2, value_coef 1.0,
# entropy 0.005, gamma 0.99 / lam 0.95 (reused from cfg), desired_kl 0.01,
# init_std 1.0 (-> log_std init 0, set on the Policy), max_grad_norm 1.0.
# epochs / minibatches reuse cfg.critic_epochs / cfg.critic_minibatches (both
# default to 5 / 4, identical to the source's 5 / 4).
CLIP = 0.2
VALUE_COEF = 1.0
ENTROPY = 0.005
DESIRED_KL = 0.01
MAX_GRAD_NORM = 1.0
_LOG2PI = math.log(2.0 * math.pi)
_LOG2PIE = math.log(2.0 * math.pi * math.e)


# --------------------------------------------------------------------------- core math
def gauss_logp(a: torch.Tensor, mu: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    """Gaussian log-prob, summed over the last axis (ppo.py L53-54).

    ``a``, ``mu``: ``(..., nu)``; ``log_std``: ``(..., nu)`` or broadcastable
    ``(nu,)``. Returns ``(...,)``.
    """
    std = torch.exp(log_std)
    return (-0.5 * ((a - mu) / std) ** 2 - log_std - 0.5 * _LOG2PI).sum(-1)


def gae(rews: torch.Tensor, dones: torch.Tensor, values: torch.Tensor,
        gamma: float, lam: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation (ppo.py L226-235, reverse scan).

    ``rews``, ``dones``: ``(T, B)``; ``values``: ``(T+1, B)`` where
    ``values[-1]`` is the bootstrap value of the final state and ``values[:-1]``
    are the per-step values. Returns ``(adv, ret)`` each ``(T, B)`` with
    ``ret = adv + values[:-1]``.
    """
    T, B = rews.shape
    v = values[:-1]                       # (T, B)
    v_next = values[-1]                   # (B,)
    adv = torch.empty_like(rews)
    adv_next = torch.zeros(B, device=rews.device, dtype=rews.dtype)
    for t in range(T - 1, -1, -1):
        d_t = dones[t]
        delta = rews[t] + gamma * v_next * (1.0 - d_t) - v[t]
        adv_t = delta + gamma * lam * (1.0 - d_t) * adv_next
        adv[t] = adv_t
        v_next = v[t]
        adv_next = adv_t
    ret = adv + v
    return adv, ret


def normalize_advantages(adv: torch.Tensor) -> torch.Tensor:
    """Population-std advantage normalization (ppo.py L243: ``.mean()`` / ``.std()``).

    JAX ``std`` defaults to ddof=0 (population); torch ``std`` defaults to ddof=1
    (sample), so compute the population std explicitly to match the reference.
    """
    return (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)


def clipped_surrogate(logp_new: torch.Tensor, logp_old: torch.Tensor,
                      adv: torch.Tensor, clip: float = CLIP) -> torch.Tensor:
    """Clipped policy surrogate (ppo.py L250-251): ``-mean(min(r*adv, clip(r)*adv))``."""
    ratio = torch.exp(logp_new - logp_old)
    s1 = ratio * adv
    s2 = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * adv
    return -torch.mean(torch.minimum(s1, s2))


def value_clip_loss(v_new: torch.Tensor, v_old: torch.Tensor, ret: torch.Tensor,
                    clip: float = CLIP) -> torch.Tensor:
    """Clipped value loss (ppo.py L253-254): ``mean(max((v-ret)^2, (v_clip-ret)^2))``."""
    v_clip = v_old + torch.clamp(v_new - v_old, -clip, clip)
    l1 = (v_new - ret) ** 2
    l2 = (v_clip - ret) ** 2
    return torch.mean(torch.maximum(l1, l2))


def entropy(log_std: torch.Tensor) -> torch.Tensor:
    """Gaussian entropy bonus (ppo.py L255): ``sum(log_std + 0.5*log(2*pi*e))``.

    ``log_std`` is state-independent (shape ``(nu,)``) -> a scalar summed over
    the action dimensions, matching the source's ``jnp.sum(...)``.
    """
    return (log_std + 0.5 * _LOG2PIE).sum()


def kl_divergence(mu_new: torch.Tensor, mu_old: torch.Tensor,
                  log_std_new: torch.Tensor, log_std_old: torch.Tensor) -> torch.Tensor:
    """KL(old || new) per sample, averaged (ppo.py L257-258, rsl_rl adaptive schedule)."""
    std_new = torch.exp(log_std_new)
    std_old = torch.exp(log_std_old)
    kl = (log_std_new - log_std_old
          + (std_old ** 2 + (mu_old - mu_new) ** 2) / (2.0 * std_new ** 2) - 0.5).sum(-1)
    return kl.mean()


# --------------------------------------------------------------------------- processor
@register_gradient("ppo")
class PPO:
    """NablaMimic PPO recipe over the imagined rollout (AC-8 / FR-8).

    ``process`` reads ``As``/``Hs``/``Gs`` (the imagined trajectory) plus the
    runner-supplied PPO rollout tensors ``rews``, ``dones``, ``X`` (critic input
    stack, ``(HZ+1, B, D)``) and ``V_old`` (``(HZ+1, B)`` critic values at
    rollout time). ``As`` are the deterministic policy means -> ``mu_old``.
    Updates ``pi`` (clipped surrogate + entropy) and ``critic`` (clipped value
    loss) for ``critic_epochs x critic_minibatches`` minibatches; the runner
    skips its own ``critic_fit`` when this processor is active.
    """

    def __init__(self, cfg):
        self.cfg = cfg

    def process(self, runner, data) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        As, Hs, Gs = data["As"], data["Hs"], data["Gs"]
        rews, dones = data["rews"], data["dones"]   # (HZ, B), detached
        V_old = data["V_old"]                        # (HZ+1, B), detached
        X_all = data["X"]                            # (HZ+1, B, D), detached
        HZ, B = rews.shape
        pi, critic = runner.pi, runner.critic
        log_std = pi.log_std
        assert log_std is not None, "PPO requires Policy(stochastic=True) (gradient='ppo')"

        # Flatten the (HZ, B, ...) rollout into (HZ*B, ...). As == mu_old because
        # the imagined rollout emits the deterministic policy mean.
        A = torch.stack(As).detach()
        H_all = torch.stack(Hs).detach()
        G_all = torch.stack(Gs).detach()
        X_old = X_all[:-1].detach()                 # (HZ, B, D) critic pre-state inputs
        with torch.no_grad():
            logp_old = gauss_logp(A, A, log_std)    # (HZ, B)
            adv, ret = gae(rews, dones, V_old, cfg.optimizer.gamma, cfg.optimizer.lam)
            adv = normalize_advantages(adv)
        N = HZ * B
        A_f = A.reshape(N, -1)
        H_f = H_all.reshape(N, *H_all.shape[2:])
        G_f = G_all.reshape(N, *G_all.shape[2:])
        X_f = X_old.reshape(N, -1)
        adv_f = adv.reshape(N)
        ret_f = ret.reshape(N)
        v_old_f = V_old[:-1].reshape(N)
        logp_old_f = logp_old.reshape(N)

        epochs = int(cfg.critic.critic_epochs)
        minibatches = max(int(cfg.critic.critic_minibatches), 1)
        mb = max(N // minibatches, 1)
        old_log_std = log_std.detach()
        params = list(pi.parameters()) + list(critic.parameters())

        last_loss = torch.zeros((), device=A_f.device)
        gn = torch.zeros((), device=A_f.device)
        for _ in range(epochs):
            perm = torch.randperm(N, device=A_f.device)
            for i in range(minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                mu_new = pi(H_f[idx], G_f[idx])
                logp_new = gauss_logp(A_f[idx], mu_new, log_std)
                surr = clipped_surrogate(logp_new, logp_old_f[idx], adv_f[idx], CLIP)
                v_new = critic(X_f[idx])
                vloss = value_clip_loss(v_new, v_old_f[idx], ret_f[idx], CLIP)
                ent = entropy(log_std)
                loss = surr + VALUE_COEF * vloss - ENTROPY * ent
                runner.opt_pi.zero_grad(set_to_none=True)
                runner.opt_v.zero_grad(set_to_none=True)
                loss.backward()
                gn = nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM)
                if cfg.systems.pi_clip_value > 0:
                    nn.utils.clip_grad_value_(params, cfg.systems.pi_clip_value)
                # rsl_rl adaptive-KL lr (ppo.py L266-269): adjust the optimizer lr
                # in place, within [1e-5, 1e-2]. Eager only — the capturable
                # (cuda_graph) path keeps its scheduled tensor lr (PPO is eager-focused).
                if not runner.capturable and torch.isfinite(gn):
                    kl = kl_divergence(mu_new.detach(), A_f[idx],
                                       log_std.detach(), old_log_std)
                    for o in (runner.opt_pi, runner.opt_v):
                        for g in o.param_groups:
                            lr = float(g["lr"]) if not torch.is_tensor(g["lr"]) else float(g["lr"].item())
                            if kl > 2.0 * DESIRED_KL:
                                lr = max(1e-5, lr / 1.5)
                            elif kl < DESIRED_KL / 2.0:
                                lr = min(1e-2, lr * 1.5)
                            if torch.is_tensor(g["lr"]):
                                g["lr"].fill_(lr)
                            else:
                                g["lr"] = lr
                if torch.isfinite(gn):
                    runner.opt_pi.step()
                    runner.opt_v.step()
                last_loss = loss.detach()
        return last_loss, gn.detach()

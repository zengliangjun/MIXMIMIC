"""AC-8 / NFR-2 (Phase 10 B2): PPO clipped objective ported from NablaMimic.

Two layers of evidence:

1. **Pure-math parity** — each torch function in ``gradients/ppo.py`` is compared
   to an inline JAX reference implementing the identical NablaMimic ``ppo.py``
   formula (lines cited inline), in **fp64**, tolerance <=1e-5 (NFR-2). Covers
   ``gauss_logp``, ``gae``, ``normalize_advantages``, ``clipped_surrogate``,
   ``value_clip_loss``, ``entropy``, ``kl_divergence``.

2. **Integration smoke** — ``gradient="ppo"`` is registered / selectable,
   ``validate()`` accepts it, and an end-to-end ``collect`` + ``policy_update``
   on a tiny eager/CPU runner stays finite. Also guards NFR-7: the default
   (non-PPO) policy carries no ``log_std`` param (zero overhead, bit-exact).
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

from mimic.assemble import build_runner
from mimic.config import validate
from mimicore.registry import GRADIENTS, get_gradient
from tasks.tracking.config.g1 import get_preset
from tasks.tracking.gradients import ppo as ppo_mod
from tasks.tracking.gradients.ppo import (
    PPO,
    clipped_surrogate,
    entropy,
    gae,
    gauss_logp,
    kl_divergence,
    normalize_advantages,
    value_clip_loss,
)

_jax_ok = importlib.util.find_spec("jax") is not None
pytestmark = pytest.mark.skipif(not _jax_ok, reason="jax not installed (AC-8 reference)")

DEV = "cpu"
_TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=8, wm_batch=8, wm_batches=1, warmup_steps=8, buffer_steps=64,
    horizon=6, seed=0,
)
_RNG = np.random.default_rng(0)


# ----------------------------------------------------------------- JAX reference
def _jax_refs():
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_enable_x64", True)
    LOG2PI = float(np.log(2.0 * np.pi))
    LOG2PIE = float(np.log(2.0 * np.pi * np.e))

    def j_gauss_logp(a, mu, log_std):  # ppo.py L53-54
        return jnp.sum(-0.5 * ((a - mu) / jnp.exp(log_std)) ** 2 - log_std - 0.5 * LOG2PI, -1)

    def j_gae(rews, dones, values, gamma, lam):  # ppo.py L226-235
        def body(carry, x):
            adv_next, v_next = carry
            r, v, d = x
            delta = r + gamma * v_next * (1.0 - d) - v
            adv = delta + gamma * lam * (1.0 - d) * adv_next
            return (adv, v), adv
        v = values[:-1]
        v_last = values[-1]
        _, adv = jax.lax.scan(body, (jnp.zeros_like(v_last), v_last), (rews, v, dones), reverse=True)
        return adv, adv + v

    def j_norm(adv):  # ppo.py L243 (population std)
        return (adv - adv.mean()) / (adv.std() + 1e-8)

    def j_surr(logp_new, logp_old, adv, clip):  # ppo.py L250-251
        ratio = jnp.exp(logp_new - logp_old)
        return -jnp.mean(jnp.minimum(ratio * adv, jnp.clip(ratio, 1 - clip, 1 + clip) * adv))

    def j_vloss(v_new, v_old, ret, clip):  # ppo.py L253-254
        v_clip = v_old + jnp.clip(v_new - v_old, -clip, clip)
        return jnp.mean(jnp.maximum((v_new - ret) ** 2, (v_clip - ret) ** 2))

    def j_entropy(log_std):  # ppo.py L255
        return jnp.sum(log_std + 0.5 * LOG2PIE)

    def j_kl(mu_new, mu_old, log_std_new, log_std_old):  # ppo.py L257-258
        std_new, std_old = jnp.exp(log_std_new), jnp.exp(log_std_old)
        return jnp.mean(jnp.sum(log_std_new - log_std_old
                                + (std_old ** 2 + (mu_old - mu_new) ** 2) / (2.0 * std_new ** 2) - 0.5, -1))

    return jnp, j_gauss_logp, j_gae, j_norm, j_surr, j_vloss, j_entropy, j_kl


def _t(x):
    return torch.tensor(np.asarray(x), dtype=torch.float64)


# ----------------------------------------------------------------- parity tests
def test_gauss_logp_parity():
    jnp, jfn, *_ = _jax_refs()
    a = _RNG.standard_normal((7, 5, 6))
    mu = _RNG.standard_normal((7, 5, 6))
    ls = _RNG.standard_normal((6,))
    torch.testing.assert_close(gauss_logp(_t(a), _t(mu), _t(ls)), _t(jfn(jnp.array(a), jnp.array(mu), jnp.array(ls))), atol=1e-5, rtol=1e-5)


def test_gae_parity():
    jnp, _, jgae, *_ = _jax_refs()
    T, B = 6, 4
    rews = _RNG.standard_normal((T, B))
    dones = (_RNG.random((T, B)) < 0.3).astype(np.float64)
    values = _RNG.standard_normal((T + 1, B))
    gamma, lam = 0.99, 0.95
    a_t, r_t = gae(_t(rews), _t(dones), _t(values), gamma, lam)
    a_j, r_j = jgae(jnp.array(rews), jnp.array(dones), jnp.array(values), gamma, lam)
    torch.testing.assert_close(a_t, _t(a_j), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(r_t, _t(r_j), atol=1e-5, rtol=1e-5)


def test_normalize_advantages_parity():
    jnp, _, _, jnorm, *_ = _jax_refs()
    adv = _RNG.standard_normal((24,))
    torch.testing.assert_close(normalize_advantages(_t(adv)), _t(jnorm(jnp.array(adv))), atol=1e-5, rtol=1e-5)


def test_clipped_surrogate_parity():
    jnp, _, _, _, jsurr, *_ = _jax_refs()
    N = 64
    logp_new = _RNG.standard_normal((N,))
    logp_old = logp_new + 0.1 * _RNG.standard_normal((N,))
    adv = _RNG.standard_normal((N,))
    clip = 0.2
    got = clipped_surrogate(_t(logp_new), _t(logp_old), _t(adv), clip)
    ref = float(jsurr(jnp.array(logp_new), jnp.array(logp_old), jnp.array(adv), clip))
    assert abs(float(got) - ref) <= 1e-5, (float(got), ref)


def test_value_clip_loss_parity():
    jnp, _, _, _, _, jvloss, *_ = _jax_refs()
    N = 64
    v_new = _RNG.standard_normal((N,))
    v_old = v_new + 0.05 * _RNG.standard_normal((N,))
    ret = _RNG.standard_normal((N,))
    clip = 0.2
    got = value_clip_loss(_t(v_new), _t(v_old), _t(ret), clip)
    ref = float(jvloss(jnp.array(v_new), jnp.array(v_old), jnp.array(ret), clip))
    assert abs(float(got) - ref) <= 1e-5, (float(got), ref)


def test_entropy_parity():
    jnp, *_, jent, _ = _jax_refs()
    ls = _RNG.standard_normal((29,))
    got = float(entropy(_t(ls)))
    ref = float(jent(jnp.array(ls)))
    assert abs(got - ref) <= 1e-5, (got, ref)


def test_kl_divergence_parity():
    jnp, *_, jkl = _jax_refs()
    N, nu = 16, 29
    mu_new = _RNG.standard_normal((N, nu))
    mu_old = mu_new + 0.1 * _RNG.standard_normal((N, nu))
    ls_new = _RNG.standard_normal((nu,))
    ls_old = ls_new + 0.05 * _RNG.standard_normal((nu,))
    got = float(kl_divergence(_t(mu_new), _t(mu_old), _t(ls_new), _t(ls_old)))
    ref = float(jkl(jnp.array(mu_new), jnp.array(mu_old), jnp.array(ls_new), jnp.array(ls_old)))
    assert abs(got - ref) <= 1e-5, (got, ref)


# ----------------------------------------------------------------- registration
def test_ppo_registered_and_selectable():
    assert "ppo" in GRADIENTS, GRADIENTS
    assert get_gradient("ppo") is PPO


def test_validate_accepts_ppo_gradient():
    validate(get_preset("supermimic").with_overrides(gradient="ppo"))


def test_no_preset_uses_ppo():
    # PPO is opt-in: all 5 presets keep their existing gradient (bit-exactness).
    for name in ("supermimic", "instanttrack", "blinkmimic", "nablamimic", "shac"):
        assert get_preset(name).gradient != "ppo", name


# ----------------------------------------------------------------- zero-overhead guard (NFR-7)
def test_default_policy_has_no_log_std():
    """Non-PPO presets build a deterministic Policy with no log_std param."""
    torch.manual_seed(0)
    r = build_runner("supermimic", backend="eager", device=DEV, overrides=_TINY)
    assert r.pi.log_std is None
    # no 'log_std' anywhere in the state dict -> bit-exact architecture
    assert "log_std" not in r.pi.state_dict()


# ----------------------------------------------------------------- integration smoke
def _build_ppo():
    torch.manual_seed(0)
    return build_runner("supermimic", backend="eager", device=DEV,
                        overrides={**_TINY, "gradient": "ppo"})


def test_ppo_policy_has_log_std():
    r = _build_ppo()
    assert r.cfg.gradient == "ppo"
    assert isinstance(r.gradient, PPO)
    assert r.pi.log_std is not None
    assert tuple(r.pi.log_std.shape) == (r.J,)
    # init 0 == log(init_std 1.0), NablaMimic ppo.py L149
    assert torch.allclose(r.pi.log_std.detach(), torch.zeros(r.J))


def test_ppo_collect_and_update_finite():
    """End-to-end: collect fills the buffer, then a PPO policy_update stays finite."""
    r = _build_ppo()
    empty = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    r.collect(32, dict(empty))
    # two updates: exercises the minibatch loop + the KL-adaptive lr path
    for _ in range(2):
        loss, v_loss, r_mean, gn, surv = r.policy_update()
        assert torch.isfinite(loss), loss
        assert torch.isfinite(gn), gn
        assert torch.isfinite(r_mean), r_mean
        assert torch.isfinite(surv), surv
    # the critic was updated inside process (not via critic_fit): its params moved
    assert any(p.grad is not None for p in r.critic.parameters())

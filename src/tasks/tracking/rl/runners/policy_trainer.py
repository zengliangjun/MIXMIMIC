"""Policy + critic update step for the tracking runners (Phase 0, refactor-only).

Extracted from :class:`tasks.tracking.rl.runners.eager.EagerRunner` so the
~200 lines of imagined-rollout policy-gradient math (imagined rollout, reward +
termination terms, PPO / direct-BPTT / perrow-clip dispatch, GAE critic fit)
live in one focused component. Behavior is byte-identical to the original
inlined method: this is a pure move, with runner-owned attributes reached through
the back-reference ``self.r`` (the runner holds nets / opts / buffer / mdp / cfg).

``EagerRunner`` keeps thin delegating methods for the externally-visible surface
(``policy_update`` / ``critic_fit`` / ``sample_valid_starts`` / ``_imag_step`` /
``_goal`` / ``_reward_term`` / ``_critic_input``) so tests that call those on the
instance, and ``CUDAGraphRunner`` (which wraps ``self.policy_update`` in
``Graphed``), keep working unchanged. Internal helpers with no external callers
(``_gae_targets`` / ``_critic_loss`` / ``_set_requires_grad``) move here entirely.

One subtlety preserved verbatim: ``gradient.process(self, data)`` is dispatched
with the *runner* instance (``self.r``), because the registry-selected processor
monkeypatched by tests (``tests/test_runner_wiring.py``) expects the runner, not
this trainer.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mimicore.state import unflatten_state
from tasks.tracking.mdp import rewards as R
from tasks.tracking.mdp import terminations as T
from tasks.tracking.rl.objective import actor_objective


def reward_term(mdp, cfg, S, f, a, a_prev):
    """Pure imagined-rollout reward + soft-termination (training objective).

    Extracted so it can be driven off a minimal duck-typed object (``mdp`` +
    ``cfg``): ``tests/test_term_penalty_equiv.py`` calls ``EagerRunner._reward_term``
    as an *unbound* method on a stub carrying only those two attributes. Behavior is
    byte-identical to the inlined version — when ``cfg.env_reward.term_penalty`` is
    None the penalty branch is skipped entirely (== pre-Phase-10).
    """
    r = mdp.reward(S, f, a, a_prev, w_contact=cfg.env_reward.contact_reward)
    d = mdp.soft_termination(S, f)
    if cfg.env_reward.term_penalty is not None:
        # Phase 10 / AC-2: smooth termination penalty on the imagined-rollout reward
        # only (training objective). Mirrors NablaMimic train.termination_penalty;
        # e_z / e_tilt come from the same shared helper as bad_pose / soft so the
        # penalty and termination math cannot drift (dual-state contract). Default
        # term_penalty=None -> this branch is skipped, byte-identical to pre-Phase-10.
        e_z, e_tilt = T.hazard_margins(S, mdp.motion, f)
        r = r + R.termination_penalty(
            e_z, e_tilt, cfg.env_reward.term_penalty,
            mdp.tcfg.term_height, mdp.tcfg.term_tilt)
    return r, d


class PolicyTrainer:
    """Owns the policy + critic update bodies; ``self.r`` is the owning runner."""

    def __init__(self, runner):
        self.r = runner

    @staticmethod
    def _set_requires_grad(m: nn.Module, flag: bool):
        for p in m.parameters():
            p.requires_grad_(flag)

    def _goal(self, f, R):
        """Policy/critic goal: reference future frames, plus the 6-D anchor tail
        (``anchor_rel_6d(R, f)``) when ``anchor_to_decoder`` is on. Off ->
        ``motion.goal`` alone (byte-identical)."""
        g = self.r.motion.goal(f, self.r.K)
        if self.r.cfg.env_reward.anchor_to_decoder:
            g = torch.cat((g, self.r.motion.anchor_rel_6d(R, f)), -1)
        return g

    def _imag_step(self, S, o_hist, a_prev, f, xi, xi_n, g, z=None):
        a = self.r.pi(o_hist, g, z)
        S1 = self.r.dynamics.step(S, a, a_prev, xi_n)
        f1 = f + 1
        o1 = self.r.mdp.add_noise(self.r.mdp.obs(S1, a, xi, f1))
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
        return S1, a, o_hist, f1, self._goal(f1, S1[1])

    def _reward_term(self, S, f, a, a_prev):
        return reward_term(self.r.mdp, self.r.cfg, S, f, a, a_prev)

    def _gae_targets(self, V, rews, dones):
        R = V[-1]
        targets = []
        for t in range(self.r.HZ - 1, -1, -1):
            R = rews[t] + self.r.cfg.optimizer.gamma * (1 - dones[t]) * ((1 - self.r.cfg.optimizer.lam) * V[t + 1] + self.r.cfg.optimizer.lam * R)
            targets.append(R)
        return torch.stack(targets[::-1])

    def _critic_loss(self, X, Y):
        return ((self.r.critic(X) - Y) ** 2).mean()

    def _critic_input(self, S, f, xi_n, g):
        return torch.cat((self.r.mdp.critic_features(S, f, xi_n), g), -1)

    def sample_valid_starts(self, B: int):
        if self.r.capturable:
            # fixed-size selection without reading the valid count on the host: stable-sort the valid
            # candidates first (only starts within H frames of a clip end are invalid, < 1%)
            s, h = self.r.buffer.sample_starts(2 * B, self.r.Hh)
            f = s["f"]
            ok = f + self.r.HZ <= self.r.motion.clip_end[self.r.motion.clip_id[f]]
            idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:B]
            return {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}
        starts, hists, n = [], [], 0
        while n < B:
            s, h = self.r.buffer.sample_starts(2 * B, self.r.Hh)
            f = s["f"]
            ok = f + self.r.HZ <= self.r.motion.clip_end[self.r.motion.clip_id[f]]
            idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
            starts.append({k: v[idx] for k, v in s.items()}), hists.append({k: v[idx] for k, v in h.items()})
            n += len(idx)
        cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
        return cat(starts), cat(hists)

    def critic_fit(self, X, rews, dones):
        c = self.r.cfg
        B = X.shape[1]
        self.r.critic.norm.update(X)
        with torch.no_grad():
            targets = self._gae_targets(self.r.critic(X), rews, dones)
        Xf = self.r._critic_feature_slice(X, c.critic.critic_pre_state)
        Xf, Yf = Xf.reshape(-1, X.shape[-1]), targets.reshape(-1)
        n = Xf.shape[0]
        mb = n // c.critic.critic_minibatches
        v_loss = torch.zeros(())
        for _ in range(c.critic.critic_epochs):
            perm = torch.randperm(n, device=self.r.dev)
            for i in range(c.critic.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                v_loss = self._critic_loss(Xf[idx], Yf[idx])
                self.r.opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.r.critic.parameters(), 1.0)
                self.r.opt_v.step()
        return v_loss

    def update(self):
        cfg = self.r.cfg
        s, h = self.sample_valid_starts(cfg.update_loop.pi_batch)
        S = unflatten_state(s["s"])
        xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
        xi_n = self.r.normalize_xi(xi)
        with torch.no_grad():
            o_hist = self.r.mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
        o_hist = self.r.mdp.add_noise(o_hist)
        self._set_requires_grad(self.r.wm, False)
        # PPO (AC-8) co-updates the critic inside gradient.process, so its grads
        # stay live here; every other recipe freezes the critic and fits it
        # separately afterward (byte-identical to pre-B2 for the non-PPO path).
        if cfg.selection.gradient != "ppo":
            self._set_requires_grad(self.r.critic, False)
        B = cfg.update_loop.pi_batch
        g0 = self._goal(f, S[1])
        g = g0
        S0 = S
        Z = None
        if cfg.systems.batch_goal_enc or cfg.env_reward.enc_hoist:  # Phase 10 B2 / AC-7: hoist encoder off the serial chain
            # enc_hoist is the NablaMimic-named flag (requires anchor_to_decoder);
            # batch_goal_enc is the generic instantTrack flag. Both produce the same
            # numerically-identical precompute: sample_valid_starts guarantees
            # f + HZ <= clip_end, so F[t] = f + t exactly matches each step's frame.
            F = f.unsqueeze(0) + torch.arange(self.r.HZ, device=f.device, dtype=f.dtype).unsqueeze(1)
            G_all = self.r.motion.goal(F.flatten(), self.r.K).view(self.r.HZ, B, -1)
            Z = self.r.pi.encode(G_all)
        Ss, As, Aps, Fs, Gs, Hs = [], [], [], [], [], []
        for t in range(self.r.HZ):
            Aps.append(a_prev)
            Hs.append(o_hist)  # policy input history for the action produced at this step
            S, a_prev, o_hist, f, g = self._imag_step(S, o_hist, a_prev, f, xi, xi_n, g,
                                                      None if Z is None else Z[t])
            Ss.append(S), As.append(a_prev), Fs.append(f), Gs.append(g)
        flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
        S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
        f_all = flat(Fs)
        r, d = self._reward_term(S_all, f_all, flat(As), flat(Aps))
        r, d = r.view(self.r.HZ, B), d.view(self.r.HZ, B)
        v_boot = self.r.critic(self._critic_input(S, f, xi_n, g))
        J, c_t, c = actor_objective(r, d, v_boot, cfg.optimizer.gamma, loop_cumprod=self.r.capturable)
        r_sum = (c_t * r).detach().sum(0)
        rews, dones = r.detach(), d.detach()
        data = {"J": J, "As": As, "Hs": Hs, "Gs": Gs}
        if cfg.selection.gradient == "ppo":
            # Phase 10 B2 / AC-8: hand the PPO processor the per-step critic
            # input stack + rollout-time values (detached) so it can run GAE +
            # the clipped value loss. The imagined actions As are the policy
            # means (== mu_old). Built under no_grad; the critic grads stay live
            # (not frozen above) so the processor can backprop into the critic.
            with torch.no_grad():
                S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(6))
                f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
                g_c = torch.cat((g0.unsqueeze(0), torch.stack(Gs)), 0).flatten(0, 1)
                xi_c = xi_n.unsqueeze(0).expand(self.r.HZ + 1, -1, -1).flatten(0, 1)
                X = self._critic_input(S_c, f_c, xi_c, g_c).view(self.r.HZ + 1, B, -1)
                self.r.critic.norm.update(X)
                V_old = self.r.critic(X).detach()
            data.update(rews=rews, dones=dones, X=X, V_old=V_old)
        # policy-gradient step delegated to the registry-selected processor
        # (direct_bptt reproduces the block below verbatim; perrow_clip_target
        # does per-row action-gradient clipping + a supervised target regression;
        # ppo does the clipped surrogate + value clip + entropy over minibatches).
        loss, gn = self.r.gradient.process(self.r, data)
        self._set_requires_grad(self.r.wm, True)
        self._set_requires_grad(self.r.critic, True)
        if cfg.selection.gradient == "ppo":
            # PPO already updated the critic inside process (clipped value loss);
            # skip the separate GAE critic fit to avoid a double update.
            v_loss = torch.zeros((), device=J.device)
        else:
            # ---------------- critic: GAE(lambda) targets over the imagined transitions ----------------
            with torch.no_grad():
                S_c = tuple(torch.cat((S0[i].unsqueeze(0), torch.stack([St[i].detach() for St in Ss])), 0).flatten(0, 1) for i in range(6))
                f_c = torch.cat((s["f"].unsqueeze(0), torch.stack(Fs)), 0).flatten()
                g_c = torch.cat((g0.unsqueeze(0), torch.stack(Gs)), 0).flatten(0, 1)
                xi_c = xi_n.unsqueeze(0).expand(self.r.HZ + 1, -1, -1).flatten(0, 1)
                X = self._critic_input(S_c, f_c, xi_c, g_c).view(self.r.HZ + 1, B, -1)
            v_loss = self.critic_fit(X, rews, dones)
        return loss, v_loss.detach(), (r_sum / self.r.HZ / R.MAX_STEP_REWARD).mean(), gn, c.mean().detach()

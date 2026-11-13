"""Eager training runner (Phase 0): collect -> fit world model -> BPTT policy + critic.

This is the minimal, numerically-faithful eager port of instantTrack ``train.py``'s
SuperMimic loop (Algorithm A.1). It drives the rerouted :class:`TrackingSim` and the
migrated :mod:`mimicore` numerics, proving the new env + dual-state terms work end-to-end
in a training loop.

Phase 6 landed: policy EMA (``pi_ema``), elementwise rotations (``fused_rot``),
batched goal encoding (``batch_goal_enc``), and the progress-triggered policy-LR
schedule (``lr_decay_ret`` / ``pi_anneal_len``). Still OMITTED here (see
docs/01_roadmap.md): eprobe reset steering, multi-stream overlap, ``torch.compile``,
and the stateful (IMU) sensing imagination path. The cosine base LR schedule over
``lr_decay_iters`` is kept; the policy multiplier ramps on top of it. On CPU
everything runs fp32 (``amp="none"``).
"""

from __future__ import annotations

import json
import math
import os
import time

import torch
import torch.nn as nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

import mimicore.mdp_eval as meval  # noqa: F401  (ensures the dual-state glue is importable)
import mimicore.rotations
from mimic.config import cfg_to_dict
from mimicore.buffer import ReplayBuffer
from mimicore.motion import CONTROL_DT
from mimicore.optim import MuonAdam
from mimicore.registry import get_dynamics, get_gradient, register_runner
from mimicore.state import flatten_state, inv_dim, unflatten_state
from tasks.tracking.config.g1 import apply_term_overrides, build_g1_runtime
from tasks.tracking.mirror import Mirror
from tasks.tracking.mdp import rewards as R
from tasks.tracking.mdp import terminations as T
from tasks.tracking.rl.checkpoint import (
    assert_resume_compatible,
    load_checkpoint,
    load_into_runner,
    save_checkpoint,
)
from tasks.tracking.rl.env import TrackingSim
from tasks.tracking.rl.nets import Critic, Policy, WorldModel, policy_ref_skip_cfg
from tasks.tracking.rl.objective import actor_objective


@register_runner("eager")
class EagerRunner:
    """Eager (non-graph) SuperMimic training loop on a single device."""

    def __init__(self, cfg, device: str):
        self.cfg = cfg
        self.dev = device
        self.capturable = cfg.selection.backend == "cuda_graph"
        if self.capturable:
            assert device.startswith("cuda"), "backend='cuda_graph' requires a CUDA device"
        c = cfg
        if device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        torch.manual_seed(c.logging.seed)
        self.amp_dtype = torch.bfloat16 if (c.perf_sched.amp == "bf16" and device.startswith("cuda")) else None

        # ---- fused_rot (Phase 6): elementwise 3x3 products. Set BEFORE building
        # the runtime so precomputed motion / kinematics tensors use the same path
        # as the online numerics (mirrors instantTrack train.py L199).
        mimicore.rotations.ELEMENTWISE = bool(c.systems.fused_rot)

        # ---- runtime (env numerics + term set) ----
        # cfg.env_cfg (Phase 7) is the single source of truth for the env-side
        # components; None -> build_g1_runtime falls back to make_default_env_cfg()
        # (== pre-Phase-7 behavior byte-for-byte). c.hist is passed as the legacy
        # obs-history source (honored only when env_cfg is None; the typed
        # env_cfg.observations.hist wins otherwise). CUDAGraphRunner inherits this
        # via super().__init__; JaxRunner has its own backend and ignores it.
        spec, kin, motion, layout, mdp, sim_cfg, terms = build_g1_runtime(
            device, motion_dir=c.logging.motion_dir, env_cfg=c.env_cfg, hist=c.rollout.hist)
        self.spec, self.motion, self.layout, self.mdp, self.terms = spec, motion, layout, mdp, terms
        self.sim_cfg = sim_cfg  # kept to build the eprobe probe simulator (Phase 6 T6)
        # Apply per-term reward/termination overrides before the env/nets read the
        # term set. Must land on both terms.cfg (sim path) and mdp.cfg (imagined
        # path) so the dual-state contract holds — apply_term_overrides enforces it.
        apply_term_overrides(self.terms, self.mdp, c.term_overrides)
        self.normalize_xi = layout.normalize
        J = spec.num_joints
        self.J = J
        # Hh (obs history length): single source is mdp.obs_cfg.hist — covers the
        # sim obs_hist buffer (L170), the imagined Policy (L116), sample_starts
        # (L455/L462), and eprobe (L302).
        self.K, self.Hh, self.HZ = c.rollout.goal_frames, mdp.obs_cfg.hist, c.rollout.horizon
        # Phase 10 B2 / AC-6: +6 anchor-relative orientation tail to the goal when
        # anchor_to_decoder is on (NablaMimic env.goal_dim = FUTURE*GOAL_FRAME_DIM + 6).
        GOAL_DIM = motion.goal_dim(self.K) + (6 if c.env_reward.anchor_to_decoder else 0)
        CRITIC_IN = inv_dim(J) + mdp.critic_extra + GOAL_DIM

        # feet for the contact reward (weight 0 by default; kept so mdp.reward matches the oracle)
        FEET = [spec.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")] if spec.name == "g1" else []
        mdp.feet = FEET
        assert c.env_reward.contact_reward == 0 or FEET, "--contact_reward needs foot bodies (g1)"

        # g1 has no IMU -> non-stateful sensing; the stateful imagination path is Phase 1
        assert spec.sensing.imu is None, "eager runner: stateful (IMU) sensing imagination not ported yet"

        # ---- mirror augmentation (Phase 1b-1): sample-time only, never written back to the buffer ----
        self.mirror = Mirror(spec, layout.slices, device) if c.systems.wm_mirror > 0 else None

        # ---- networks ----
        self.wm = WorldModel(J, layout.dim, use_prev_action=spec.has_action_delay,
                             hidden=tuple(c.network.wm_hidden), structured=c.network.wm_structured, dt=CONTROL_DT,
                             amp=self.amp_dtype, no_sync=c.perf_sched.no_sync).to(device)
        # ---- imagined-rollout dynamics (L2 axis A): registry-selected (Phase 3) ----
        # "learned_wm" forwards to self.wm.step, bit-identical to the pre-Phase-3
        # hardcoded path; other impls (e.g. "toy") plug in without touching the runner.
        self.dynamics = get_dynamics(c.selection.dynamics)(self.wm)
        # ---- policy-gradient recipe (L2 axis B): registry-selected (Phase 3) ----
        # direct_bptt reproduces the pre-Phase-3 policy_update gradient verbatim;
        # perrow_clip_target ports NablaMimic's action-target math (spec F3 / F4.3).
        self.gradient = get_gradient(c.selection.gradient)(c)
        ref_skip = policy_ref_skip_cfg(spec) if c.env_reward.pi_ref_skip else None
        self.pi = Policy(mdp.obs_dim, GOAL_DIM, J, hist=self.Hh, enc_hidden=tuple(c.network.enc_hidden),
                         dec_hidden=tuple(c.network.dec_hidden), ref_skip=ref_skip,
                         anchor_to_decoder=c.env_reward.anchor_to_decoder,
                         stochastic=(c.selection.gradient == "ppo"), amp=self.amp_dtype,
                         no_sync=c.perf_sched.no_sync).to(device)
        self.critic = Critic(CRITIC_IN, amp=self.amp_dtype, no_sync=c.perf_sched.no_sync).to(device)
        # ---- policy EMA (Phase 6): collect / train use the live ``self.pi``; ``pi_avg``
        # is the Polyak-averaged policy saved as checkpoint["pi"] (what eval loads).
        # ``None`` when pi_ema == 0 → bit-exact identical to the pre-Phase-6 path.
        self.pi_avg = (AveragedModel(self.pi, multi_avg_fn=get_ema_multi_avg_fn(c.systems.pi_ema),
                                     use_buffers=True) if c.systems.pi_ema > 0 else None)

        # ---- optimizers: muon on the hidden matrices of the MLPs, Adam elsewhere; critic always Adam ----
        cap, fused = self.capturable, c.perf_sched.fused_adam

        def _adam_kw(base_lr: float) -> dict:
            # capturable: lr is a 0-dim device tensor (filled every iter) so the captured step follows
            # the schedule, and Adam keeps its step on the GPU; eager: host float lr.
            if cap:
                return {"lr": torch.tensor(float(base_lr), device=device), "fused": True, "capturable": True}
            # eager: omit `fused` when disabled so torch auto-selects (matches the reference's
            # `**{}` spread); passing fused=False would force the non-fused kernel and diverge.
            return {"lr": base_lr, **({"fused": True} if fused else {})}

        if c.optimizer.wm_opt == "muon":
            self.opt_wm = MuonAdam(self.wm, [self.wm.net], lr=c.optimizer.lr, betas=(0.9, 0.999), fused=fused, capturable=cap)
        else:
            self.opt_wm = torch.optim.Adam(self.wm.parameters(), **_adam_kw(c.optimizer.lr))
        if c.optimizer.pi_opt == "muon":
            self.opt_pi = MuonAdam(self.pi, [self.pi.enc, self.pi.dec], lr=c.optimizer.lr, betas=(c.optimizer.pi_beta1, 0.95),
                                   fused=fused, capturable=cap)
        else:
            self.opt_pi = torch.optim.Adam(self.pi.parameters(), betas=(c.optimizer.pi_beta1, 0.95), **_adam_kw(c.optimizer.lr))
        self.opt_v = torch.optim.Adam(self.critic.parameters(), **_adam_kw(c.optimizer.lr))
        # --no_sync: device counter of skipped non-finite policy updates (no host read in the graphed path)
        self.nonfinite = torch.zeros((), dtype=torch.long, device=device) if cap else None

        # per-component error floors (pos, rot, lin vel, ang vel, q, qd increments)
        self.ERR_FLOOR = torch.cat((torch.full((3,), 3e-3), torch.full((3,), 5e-3), torch.full((3,), 2e-2),
                                     torch.full((3,), 5e-2), torch.full((J,), 3e-3), torch.full((J,), 5e-2))).to(device)

        # ---- env + buffer ----
        self.env = TrackingSim(sim_cfg, c.rollout.num_envs, spec, motion, mdp, device, gamma=c.optimizer.gamma,
                               eval_mode=c.eval.play, fail_reset=c.env_reward.fail_reset, bin_fix=c.env_reward.bin_fix,
                               reset_masked=c.env_reward.reset_masked,
                               reset_sampling=c.env_reward.reset_sampling, uniform_over=c.env_reward.uniform_over,
                               terms=terms)
        if c.env_reward.reset_masked:
            # Phase 6 (T5): keep the focus distribution in fixed device tensors so a
            # captured reset_masked follows them (mirrors instantTrack train.py L793-794).
            # No-op on the reset distribution when focus is off (share 0 → probs unchanged).
            self.env.use_static_focus()
        # ---- eprobe (Phase 6 T6): evaluation-guided reset steering. Inert when
        # eprobe_share == 0 (default): no probe sim, no sweep, no set_focus calls.
        self.ep_enabled = c.eprobe.eprobe_share > 0
        if self.ep_enabled:
            self._eprobe_setup()
        self.buffer = ReplayBuffer(c.rollout.buffer_steps, c.rollout.num_envs, device, J, layout.dim, None, None)
        self.obs_hist = torch.zeros(c.rollout.num_envs, self.Hh, mdp.obs_dim, device=device)

        self.sim_steps = 0
        self.step_acc = 0.0
        # ---- Phase 6 (T4): progress-triggered policy-LR ramp arm point ----
        # ``None`` until the training return reaches ``lr_decay_ret`` (or the
        # ``lr_decay_by`` deadline); restored from a checkpoint on resume. Default
        # off (``lr_decay_ret == 0``) → stays None → ``_pi_mult`` is a constant.
        self.decay_at = None
        # ---- checkpoint: resume training or load eval policy (Phase 2) ----
        self.start_it = 0
        self._wall_offset = 0.0
        if c.checkpoint.resume:
            ck = load_checkpoint(c.checkpoint.resume, map_location=device)
            assert_resume_compatible(c, ck)           # G6: reject cross-arch resume before loading weights
            it, sim, wall = load_into_runner(self, ck, map_location=device)
            self.start_it = it
            self.sim_steps = sim
            self._wall_offset = wall
        elif c.checkpoint.ckpt:
            # play/eval: load only the policy weights (buffer / sim / RNG start fresh)
            ck = load_checkpoint(c.checkpoint.ckpt, map_location=device)
            self.pi.load_state_dict(ck["pi"])
        # update-callables: EagerRunner calls the bare methods; CUDAGraphRunner swaps in Graphed wrappers.
        self._g_wm = self.wm_update
        self._g_pi = self.policy_update

    # ------------------------------------------------------------------ helpers
    def lr_at(self, it: int) -> float:
        if it >= self.cfg.lr_schedule.lr_decay_iters:
            return self.cfg.optimizer.lr * 0.03
        return self.cfg.optimizer.lr * (0.03 + 0.97 * 0.5 * (1 + math.cos(math.pi * it / self.cfg.lr_schedule.lr_decay_iters)))

    def _pi_mult(self, it: int) -> float:
        """Policy-LR multiplier for iteration ``it`` (Phase 6 T4).

        Mirrors instantTrack ``train.py`` L1057-1062 exactly:
          * before the trigger (``decay_at is None``): constant ``pi_lr_mult``;
          * after the trigger: ramps linearly ``pi_lr_mult → 1`` over
            ``lr_decay_len`` iters;
          * once the ramp ends (and ``pi_anneal_len > 0``): cosine-anneals
            ``1 → pi_anneal_min`` over ``pi_anneal_len`` iters, then holds.
        Default-off (``decay_at is None``) → returns ``pi_lr_mult`` unchanged,
        bit-exact identical to the pre-Phase-6 path.
        """
        c = self.cfg
        pi_mult = c.lr_schedule.pi_lr_mult
        if self.decay_at is None:
            return pi_mult
        pi_mult = c.lr_schedule.pi_lr_mult + (1.0 - c.lr_schedule.pi_lr_mult) * min(
            1.0, (it - self.decay_at) / max(c.lr_schedule.lr_decay_len, 1))
        if c.lr_schedule.pi_anneal_len > 0 and it >= self.decay_at + c.lr_schedule.lr_decay_len:
            u = min(1.0, (it - self.decay_at - c.lr_schedule.lr_decay_len) / c.lr_schedule.pi_anneal_len)
            pi_mult = c.lr_schedule.pi_anneal_min + (1.0 - c.lr_schedule.pi_anneal_min) * 0.5 * (1 + math.cos(math.pi * u))
        return pi_mult

    def _arm_lr_decay(self, it: int, stats: dict) -> None:
        """Arm the progress-triggered policy-LR ramp (Phase 6 T4).

        Mirrors instantTrack ``train.py`` L1137-1141: fired once per log window
        from ``run()`` (the same cadence as the reference). When the window-mean
        training return reaches ``lr_decay_ret`` — or the ``lr_decay_by`` deadline
        hits — and the trigger has not fired yet, set ``decay_at = it + 1`` so
        ``_pi_mult`` starts ramping on the next iteration. NaN entries (emitted by
        ``--reset_masked`` when an episode has not ended) are skipped, matching the
        reference's ``mean_nn``. No-op when ``lr_decay_ret == 0`` (default).
        """
        c = self.cfg
        if c.lr_schedule.lr_decay_ret <= 0 or self.decay_at is not None:
            return
        vals = [float(v) for v in stats.get("ep_ret", []) if float(v) == float(v)]
        mean_ep_ret = float(sum(vals) / max(len(vals), 1))
        deadline = c.lr_schedule.lr_decay_by > 0 and it + 1 >= c.lr_schedule.lr_decay_by
        if mean_ep_ret >= c.lr_schedule.lr_decay_ret or deadline:
            self.decay_at = it + 1
            why = (f"training return {mean_ep_ret:.3f} >= {c.lr_schedule.lr_decay_ret}"
                   if mean_ep_ret >= c.lr_schedule.lr_decay_ret else f"deadline lr_decay_by {c.lr_schedule.lr_decay_by}")
            print(f"--lr_decay_ret: {why} at it {it + 1}: policy LR x{c.lr_schedule.pi_lr_mult} -> x1 "
                  f"over {c.lr_schedule.lr_decay_len} its", flush=True)

    # ============================================================ eprobe (Phase 6 T6)
    # Faithful port of instantTrack train.py L808-1012: an evaluation-mode sweep of
    # the EMA policy over all clips marks first-failure frames; the per-bin failure
    # counts are spread over ``eprobe_win`` bins before each failure and fed to
    # ``env.set_focus`` so a share of training resets target pre-failure windows.
    # Inert when ``eprobe_share == 0`` (default): no probe sim, no sweep, no focus.
    @torch.no_grad()
    def _eprobe_setup(self) -> None:
        c, m, dev = self.cfg, self.motion, self.dev
        assert self.pi_avg is not None, "eprobe_share > 0 requires pi_ema > 0 (sweep rolls out the EMA policy)"
        # one tile every eprobe_tile frames within each clip (excluding the last frame)
        ep_tile = torch.cat([torch.arange(int(m.clip_start[ci]), int(m.clip_end[ci]) - 1, c.eprobe.eprobe_tile)
                             for ci in range(len(m.names))]).to(dev)
        self.ep_tile = ep_tile
        self.ep_n_tile = int(ep_tile.numel())
        self.ep_p = min(c.eprobe.eprobe_active, self.ep_n_tile) if c.eprobe.eprobe_active > 0 else self.ep_n_tile
        self.ep_tile_score = torch.zeros(self.ep_n_tile, device=dev)               # decayed failures per tile
        self.ep_tile_age = (torch.full((self.ep_n_tile,), 1 << 20, dtype=torch.long, device=dev)
                            + torch.randperm(self.ep_n_tile, device=dev))         # sweeps since last probed
        self.ep_sel = [torch.arange(self.ep_p, device=dev)]
        self.ep_fail = torch.zeros(m.num_bins, device=dev)                          # decayed first-failure counts / bin
        # bin b -> next bin of the same clip (or itself at the clip end); walking it
        # eprobe_win times spreads a failure weight back over the window before it.
        nxt = torch.arange(m.num_bins, device=dev) + 1
        self.ep_next = torch.where((nxt < m.num_bins) & (m.bin_clip[nxt.clamp(max=m.num_bins - 1)] == m.bin_clip),
                                   nxt, nxt - 1)
        # probe simulator: eval-mode, no DR, no reset noise (clean deployed-policy rollouts)
        self.penv = TrackingSim(self.sim_cfg, self.ep_p, self.spec, self.motion, self.mdp, dev,
                                eval_mode=True, randomize=False, reset_noise=False,
                                reset_sampling=c.env_reward.reset_sampling, uniform_over=c.env_reward.uniform_over)
        if c.eprobe.eprobe_graph or c.eprobe.eprobe_async:
            # T6 implements the numerically-identical eager sweep; graph/async capture
            # (perf only) is wired in T7 alongside collect_graph.
            print("--eprobe: eprobe_graph/eprobe_async requested; using eager sweep (numerically identical)",
                  flush=True)
        print(f"--eprobe: {self.ep_p} probe worlds of {self.ep_n_tile} tiles of {c.eprobe.eprobe_tile} frames",
              flush=True)

    def _eprobe_select(self) -> torch.Tensor:
        """Tile index of each probe world for the next sweep (instantTrack L832-841)."""
        if self.ep_p == self.ep_n_tile:
            return torch.arange(self.ep_n_tile, device=self.dev)
        nf = min(int((self.ep_tile_score > 0).sum()), self.ep_p // 2)
        hot = torch.argsort(self.ep_tile_score, descending=True)[:nf]
        age = self.ep_tile_age.clone()
        age[hot] = -1
        rest = torch.argsort(age, descending=True)[: self.ep_p - nf]
        return torch.cat((hot, rest))

    @torch.no_grad()
    def _eprobe_sweep_eager(self, n_steps: int, stop: torch.Tensor, fcap: torch.Tensor) -> torch.Tensor:
        """Roll out the EMA policy on the probe sim; return each probe's first-failure
        frame (-1 if it survived) — instantTrack L844-860."""
        penv, m, K, Hh = self.penv, self.motion, self.K, self.Hh
        pi = self.pi_avg.module
        hist = None
        fail_f = torch.full((self.ep_p,), -1, dtype=torch.long, device=self.dev)
        for _ in range(n_steps):
            o = penv.observe()
            hist = (o.unsqueeze(1).repeat(1, Hh, 1) if hist is None
                    else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1))
            a = pi(hist, self._goal(penv.f, penv.state()[1]))
            alive = ~penv.done_eval.clone()
            f_now = penv.f.clone()
            out = penv.step(a)
            bad = out["term"] | ~torch.isfinite(a).all(-1)
            fail_f = torch.where(alive & bad, f_now, fail_f)   # a non-finite action counts as failed
            penv.done_eval |= penv.f >= stop
            penv.f = torch.minimum(penv.f, fcap)
            if bool(penv.done_eval.all()):
                break
        return fail_f

    @torch.no_grad()
    def _eprobe_burst(self, it: int) -> None:
        """One sweep over the selected tiles; updates failure stats + reset focus — L937-965."""
        c, m, dev = self.cfg, self.motion, self.dev
        t0 = time.time()
        self.ep_sel[0] = self._eprobe_select()
        tiles = self.ep_tile[self.ep_sel[0]]
        cid = m.clip_id[tiles]
        lead = int(torch.randint(c.eprobe.eprobe_lead_min, c.eprobe.eprobe_lead_max + 1, (1,)))
        f0 = torch.maximum(tiles - lead, m.clip_start[cid])
        stop = torch.minimum(tiles + c.eprobe.eprobe_tile, m.clip_end[cid])
        fcap = torch.minimum(stop, m.clip_end[cid] - 1)
        penv = self.penv
        penv.done_eval[:] = False
        penv.failed_eval[:] = False
        penv.reset(torch.arange(self.ep_p, device=dev), f0)
        fail_f = self._eprobe_sweep_eager(lead + c.eprobe.eprobe_tile, stop, fcap)
        self._eprobe_finish(it, lead, t0, fail_f)

    @torch.no_grad()
    def _eprobe_finish(self, it: int, lead: int, t0: float, fail_f: torch.Tensor) -> None:
        """Update tile/bin failure stats and steer the reset focus — instantTrack L994-1012."""
        c, m, dev, P = self.cfg, self.motion, self.dev, self.ep_p
        self.ep_tile_score.mul_(c.eprobe.eprobe_decay)
        self.ep_tile_score.index_add_(0, self.ep_sel[0], (fail_f >= 0).float())
        self.ep_tile_age.add_(1)
        self.ep_tile_age[self.ep_sel[0]] = 0
        self.ep_fail.mul_(c.eprobe.eprobe_decay)
        fb = m.frame_bin[fail_f[fail_f >= 0].clamp(max=m.num_frames - 1)]
        self.ep_fail.index_add_(0, fb, torch.ones_like(fb, dtype=self.ep_fail.dtype))
        if float(self.ep_fail.sum()) > 0:
            w, q = self.ep_fail.clone(), self.ep_fail.clone()
            nb = torch.arange(m.num_bins, device=dev)
            for _ in range(c.eprobe.eprobe_win):  # q[b] = sum of w over b .. b+win (same clip)
                w = w[self.ep_next] * (self.ep_next != nb).float()
                q += w
            self.env.set_focus(q / q.sum(), c.eprobe.eprobe_share)
        nf = int((fail_f >= 0).sum())
        print(f"--eprobe it {it}: lead {lead} | {nf}/{P} failures | {time.time() - t0:.1f} s", flush=True)

    @staticmethod
    def _set_requires_grad(m: nn.Module, flag: bool):
        for p in m.parameters():
            p.requires_grad_(flag)

    @staticmethod
    def _ema_lerp_weight(pi_ema: float, actor_ema_warmup: bool, n: int) -> float:
        """Phase 10 T6 / AC-5: weight on the live policy in the EMA lerp.

        NablaMimic ``train.py`` L840: the EMA retention on the running average is
        ``min(pi_ema, (1 + n) / (10 + n))`` when ``actor_ema_warmup`` is on (a short
        warmup that weights the live policy heavily in the first updates), else
        ``pi_ema``. The lerp weight on the live policy is ``1 - retention``. ``n`` is
        the number of averages already performed (``AveragedModel.n_averaged`` read
        before the increment). Pure host arithmetic → graph-capture-safe, identical
        to the existing ``1 - pi_ema`` scalar.
        """
        retention = min(pi_ema, (1.0 + n) / (10.0 + n)) if actor_ema_warmup else pi_ema
        return 1.0 - retention

    @torch.no_grad()
    def _ema_step(self):
        """Polyak EMA of the live policy into ``pi_avg`` (Phase 6; warmup in Phase 10).

        Mirrors instantTrack ``train.py::ema_update``: a ``_foreach_lerp_`` over
        params + buffers, no host-side first-call test (graph-capture-safe). ``pi_avg``
        is constructed as a deepcopy of the live policy, so the first lerp is a no-op
        (avg == live), matching the reference's first-call copy. No-op when
        ``pi_avg is None`` (i.e. ``pi_ema == 0``). With ``actor_ema_warmup`` the lerp
        weight follows ``_ema_lerp_weight``; without it the weight is exactly
        ``1 - pi_ema`` (bit-exact pre-Phase-10 behavior).
        """
        avg = self.pi_avg
        if avg is None:
            return
        decay = self._ema_lerp_weight(self.cfg.systems.pi_ema, self.cfg.systems.actor_ema_warmup, int(avg.n_averaged))
        a = list(avg.module.parameters()) + list(avg.module.buffers())
        live = [t.detach() for t in list(self.pi.parameters()) + list(self.pi.buffers())]
        torch._foreach_lerp_(a, live, decay)
        avg.n_averaged += 1

    def _wm_rollout(self, s, a, a_prev, xi):
        S = unflatten_state(s[:, 0])
        preds = []
        for j in range(self.cfg.rollout.wm_window):
            S = self.wm.step(S, a[:, j], a_prev[:, j], self.normalize_xi(xi[:, j]))
            preds.append(S)
        return tuple(torch.stack([P[i] for P in preds], 1) for i in range(6))

    def _wm_err(self, S_hat, s1, mask):
        std = torch.maximum(self.wm.inc_norm.std(), self.ERR_FLOOR)
        S1 = unflatten_state(s1)
        e = (self.wm.state_error(S_hat, S1) / std) ** 2
        e = e.mean(-1)
        return (e * mask).sum() / s1.shape[0], e[:, -1]

    def _goal(self, f, R):
        """Policy/critic goal: reference future frames, plus the 6-D anchor tail
        (``anchor_rel_6d(R, f)``) when ``anchor_to_decoder`` is on. Off →
        ``motion.goal`` alone (byte-identical)."""
        g = self.motion.goal(f, self.K)
        if self.cfg.env_reward.anchor_to_decoder:
            g = torch.cat((g, self.motion.anchor_rel_6d(R, f)), -1)
        return g

    def _imag_step(self, S, o_hist, a_prev, f, xi, xi_n, g, z=None):
        a = self.pi(o_hist, g, z)
        S1 = self.dynamics.step(S, a, a_prev, xi_n)
        f1 = f + 1
        o1 = self.mdp.add_noise(self.mdp.obs(S1, a, xi, f1))
        o_hist = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
        return S1, a, o_hist, f1, self._goal(f1, S1[1])

    def _reward_term(self, S, f, a, a_prev):
        r = self.mdp.reward(S, f, a, a_prev, w_contact=self.cfg.env_reward.contact_reward)
        d = self.mdp.soft_termination(S, f)
        if self.cfg.env_reward.term_penalty is not None:
            # Phase 10 / AC-2: smooth termination penalty on the imagined-rollout reward
            # only (training objective). Mirrors NablaMimic train.termination_penalty;
            # e_z / e_tilt come from the same shared helper as bad_pose / soft so the
            # penalty and termination math cannot drift (dual-state contract). Default
            # term_penalty=None → this branch is skipped, byte-identical to pre-Phase-10.
            e_z, e_tilt = T.hazard_margins(S, self.mdp.motion, f)
            r = r + R.termination_penalty(
                e_z, e_tilt, self.cfg.env_reward.term_penalty,
                self.mdp.tcfg.term_height, self.mdp.tcfg.term_tilt)
        return r, d

    def _gae_targets(self, V, rews, dones):
        R = V[-1]
        targets = []
        for t in range(self.HZ - 1, -1, -1):
            R = rews[t] + self.cfg.optimizer.gamma * (1 - dones[t]) * ((1 - self.cfg.optimizer.lam) * V[t + 1] + self.cfg.optimizer.lam * R)
            targets.append(R)
        return torch.stack(targets[::-1])

    @staticmethod
    def _critic_feature_slice(X, critic_pre_state):
        """Select the critic regression features from the (HZ+1, B, D) state-feature stack X.

        Phase 10 (T2): ``targets[t]`` (from ``_gae_targets``) estimates the return from the
        pre-state of transition t. With ``critic_pre_state=True`` (default) the critic is fit
        on the pre-state features ``X[:-1]``; with ``False`` it is fit on the post-state
        features ``X[1:]`` — mirroring NablaMimic ``cobs_pre`` vs ``cobs``.
        """
        return X[:-1] if critic_pre_state else X[1:]

    def _critic_loss(self, X, Y):
        return ((self.critic(X) - Y) ** 2).mean()

    def _wm_norm_data(self, S0, S1, a, a_prev, xi):
        return (self.wm.inputs(S0, a, a_prev, self.normalize_xi(xi)),
                self.wm.targets(S0, S1), WorldModel.increments(S0, S1))

    def _critic_input(self, S, f, xi_n, g):
        return torch.cat((self.mdp.critic_features(S, f, xi_n), g), -1)

    # ------------------------------------------------------------------ updates
    def _mirror_windows(self, w: dict, n: int) -> dict:
        """Replace the first n windows by their mirror images (states, actions, sim context)."""
        out = dict(w)
        ms = lambda x: flatten_state(self.mirror.state(unflatten_state(x)))  # noqa: E731
        for k, fn in (("s", ms), ("s1", ms), ("a", self.mirror.joints), ("a_prev", self.mirror.joints), ("xi", self.mirror.xi)):
            out[k] = torch.cat((fn(w[k][:n]), w[k][n:]))
        return out

    def wm_update(self):
        w = self.buffer.sample_windows(self.cfg.update_loop.wm_batch, self.cfg.rollout.wm_window)
        if self.mirror is not None:
            w = self._mirror_windows(w, int(self.cfg.update_loop.wm_batch * self.cfg.systems.wm_mirror))
        S_hat = self._wm_rollout(w["s"], w["a"], w["a_prev"], w["xi"])
        loss, e_last = self._wm_err(S_hat, w["s1"], w["mask"])
        self.opt_wm.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
        self.opt_wm.step()
        m = w["mask"][:, -1]
        return loss.detach() / self.cfg.rollout.wm_window, (e_last.detach() * m).sum() / m.sum().clamp(min=1)

    def sample_valid_starts(self, B: int):
        if self.capturable:
            # fixed-size selection without reading the valid count on the host: stable-sort the valid
            # candidates first (only starts within H frames of a clip end are invalid, < 1%)
            s, h = self.buffer.sample_starts(2 * B, self.Hh)
            f = s["f"]
            ok = f + self.HZ <= self.motion.clip_end[self.motion.clip_id[f]]
            idx = torch.sort((~ok).to(torch.uint8), stable=True).indices[:B]
            return {k: v[idx] for k, v in s.items()}, {k: v[idx] for k, v in h.items()}
        starts, hists, n = [], [], 0
        while n < B:
            s, h = self.buffer.sample_starts(2 * B, self.Hh)
            f = s["f"]
            ok = f + self.HZ <= self.motion.clip_end[self.motion.clip_id[f]]
            idx = ok.nonzero(as_tuple=False).squeeze(-1)[: B - n]
            starts.append({k: v[idx] for k, v in s.items()}), hists.append({k: v[idx] for k, v in h.items()})
            n += len(idx)
        cat = lambda ds: {k: torch.cat([d[k] for d in ds]) for k in ds[0]}  # noqa: E731
        return cat(starts), cat(hists)

    def policy_update(self):
        cfg = self.cfg
        s, h = self.sample_valid_starts(cfg.update_loop.pi_batch)
        S = unflatten_state(s["s"])
        xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
        xi_n = self.normalize_xi(xi)
        with torch.no_grad():
            o_hist = self.mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
        o_hist = self.mdp.add_noise(o_hist)
        self._set_requires_grad(self.wm, False)
        # PPO (AC-8) co-updates the critic inside gradient.process, so its grads
        # stay live here; every other recipe freezes the critic and fits it
        # separately afterward (byte-identical to pre-B2 for the non-PPO path).
        if cfg.selection.gradient != "ppo":
            self._set_requires_grad(self.critic, False)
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
            F = f.unsqueeze(0) + torch.arange(self.HZ, device=f.device, dtype=f.dtype).unsqueeze(1)
            G_all = self.motion.goal(F.flatten(), self.K).view(self.HZ, B, -1)
            Z = self.pi.encode(G_all)
        Ss, As, Aps, Fs, Gs, Hs = [], [], [], [], [], []
        for t in range(self.HZ):
            Aps.append(a_prev)
            Hs.append(o_hist)  # policy input history for the action produced at this step
            S, a_prev, o_hist, f, g = self._imag_step(S, o_hist, a_prev, f, xi, xi_n, g,
                                                      None if Z is None else Z[t])
            Ss.append(S), As.append(a_prev), Fs.append(f), Gs.append(g)
        flat = lambda xs: torch.stack(xs).flatten(0, 1)  # noqa: E731  (H*B, ...)
        S_all = tuple(flat([St[i] for St in Ss]) for i in range(6))
        f_all = flat(Fs)
        r, d = self._reward_term(S_all, f_all, flat(As), flat(Aps))
        r, d = r.view(self.HZ, B), d.view(self.HZ, B)
        v_boot = self.critic(self._critic_input(S, f, xi_n, g))
        J, c_t, c = actor_objective(r, d, v_boot, cfg.optimizer.gamma, loop_cumprod=self.capturable)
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
                xi_c = xi_n.unsqueeze(0).expand(self.HZ + 1, -1, -1).flatten(0, 1)
                X = self._critic_input(S_c, f_c, xi_c, g_c).view(self.HZ + 1, B, -1)
                self.critic.norm.update(X)
                V_old = self.critic(X).detach()
            data.update(rews=rews, dones=dones, X=X, V_old=V_old)
        # policy-gradient step delegated to the registry-selected processor
        # (direct_bptt reproduces the block below verbatim; perrow_clip_target
        # does per-row action-gradient clipping + a supervised target regression;
        # ppo does the clipped surrogate + value clip + entropy over minibatches).
        loss, gn = self.gradient.process(self, data)
        self._set_requires_grad(self.wm, True)
        self._set_requires_grad(self.critic, True)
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
                xi_c = xi_n.unsqueeze(0).expand(self.HZ + 1, -1, -1).flatten(0, 1)
                X = self._critic_input(S_c, f_c, xi_c, g_c).view(self.HZ + 1, B, -1)
            v_loss = self.critic_fit(X, rews, dones)
        return loss, v_loss.detach(), (r_sum / self.HZ / R.MAX_STEP_REWARD).mean(), gn, c.mean().detach()

    def critic_fit(self, X, rews, dones):
        c = self.cfg
        B = X.shape[1]
        self.critic.norm.update(X)
        with torch.no_grad():
            targets = self._gae_targets(self.critic(X), rews, dones)
        Xf = self._critic_feature_slice(X, c.critic.critic_pre_state)
        Xf, Yf = Xf.reshape(-1, X.shape[-1]), targets.reshape(-1)
        n = Xf.shape[0]
        mb = n // c.critic.critic_minibatches
        v_loss = torch.zeros(())
        for _ in range(c.critic.critic_epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(c.critic.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                v_loss = self._critic_loss(Xf[idx], Yf[idx])
                self.opt_v.zero_grad(set_to_none=True)
                v_loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_v.step()
        return v_loss

    # ------------------------------------------------------------------ collect
    @torch.no_grad()
    def collect(self, n_steps: int, stats: dict):
        c = self.cfg
        for _ in range(n_steps):
            o = self.env.observe()
            fresh = self.env.ep_step == 0
            self.obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(self.obs_hist),
                                        torch.cat((self.obs_hist[:, 1:], o.unsqueeze(1)), 1))
            g = self._goal(self.env.f, self.env.state()[1])
            self.pi.obs_norm.update(o)
            self.pi.update_goal_norm(g)
            a = self.pi(self.obs_hist, g)
            a = torch.clamp(a + c.optimizer.action_noise * torch.randn_like(a), -20, 20)
            out = self.env.step(a)
            self.buffer.add(out)
            S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
            wm_in, wm_out, wm_inc = self._wm_norm_data(S0, S1, out["a"], out["a_prev"], out["xi"])
            self.wm.in_norm.update(wm_in)
            self.wm.out_norm.update(wm_out)
            self.wm.inc_norm.update(wm_inc)
            self.sim_steps += c.rollout.num_envs
            stats["r"].append(out["r"].mean() / R.MAX_STEP_REWARD)
            if "ep_len" in out:
                stats["ep_len"].append(out["ep_len"].mean())
                stats["ep_ret"].append(out["ep_ret_norm"].mean())
                stats["term"].append(out["term"].float().sum())
                stats["done"].append(out["done"].float().sum())
            elif "n_done" in out:
                # Phase 6 (T5): reset_masked / step_tail_masked emits per-step
                # sums; the mean is NaN when no episode ended this step and is
                # skipped by mean_nn in _log (mirrors instantTrack L756-759).
                n_done = out["n_done"]
                stats["ep_len"].append(out["ep_len_sum"] / n_done)
                stats["ep_ret"].append(out["ep_ret_norm_sum"] / n_done)
                stats["term"].append(out["term"].float().sum())
                stats["done"].append(out["done"].float().sum())

    # ------------------------------------------------------------------ loop
    def _log(self, it: int, agg: dict, stats: dict, t_log: float, t_start: float):
        c = self.cfg
        mean = lambda x: float(sum(float(v) for v in x) / max(len(x), 1))  # noqa: E731
        mean_nn = lambda x: mean([v for v in (float(v) for v in x) if v == v])  # noqa: E731
        wall_h = (time.time() - t_start) / 3600
        term_frac = float(sum(float(v) for v in stats["term"]) / max(sum(float(v) for v in stats["done"]), 1))
        row = [it + 1, wall_h, self.sim_steps, mean(agg["wm"]), mean(agg["wm8"]), mean(agg["pi"]),
               mean(agg["v"]), mean(agg["ir"]), mean(agg["gn"]), mean(agg["surv"]), mean(stats["r"]),
               mean_nn(stats["ep_len"]), mean_nn(stats["ep_ret"]), term_frac]
        print(f"it {it + 1} | {wall_h:.3f} h | wm {row[3]:.4f} e8 {row[4]:.4f} | pi {row[5]:.3f} v {row[6]:.4f} "
              f"imag_r {row[7]:.3f} surv {row[9]:.3f} | sim_r {row[10]:.3f} ep_len {row[11]:.1f} ep_ret {row[12]:.3f} "
              f"term {term_frac:.2f}", flush=True)
        csv_path = getattr(self, "_csv_path", None)
        if csv_path:
            with open(csv_path, "a") as f:
                f.write(",".join(f"{v:.6g}" if isinstance(v, float) else str(v) for v in row) + "\n")
        return math.isfinite(row[3]) and (not agg["pi"] or math.isfinite(row[5]))

    def _maybe_save(self, it: int, t_start: float) -> None:
        """Periodic checkpoint save (ckpt_every / ckpt_minutes) when run_dir is set."""
        c = self.cfg
        wall = time.time() - t_start
        every_hit = c.checkpoint.ckpt_every is not None and it % c.checkpoint.ckpt_every == 0
        min_hit = c.checkpoint.ckpt_minutes > 0 and (wall - self._last_ckpt_wall) >= c.checkpoint.ckpt_minutes * 60.0
        if every_hit or min_hit:
            save_checkpoint(self, c.checkpoint.run_dir, it=it, full=True, wall_time=wall, light=c.checkpoint.ckpt_light)
            self._last_ckpt_wall = wall

    def run(self):
        c = self.cfg
        # ---- checkpoint bookkeeping (Phase 2): args.json + train_log.csv header ----
        run_dir = c.checkpoint.run_dir
        self._csv_path = None
        self._last_ckpt_wall = 0.0
        if run_dir:
            os.makedirs(run_dir, exist_ok=True)
            args = cfg_to_dict(c)
            args["preset_name"] = getattr(self, "preset_name", None)
            with open(os.path.join(run_dir, "args.json"), "w") as f:
                json.dump(args, f, indent=2)
            self._csv_path = os.path.join(run_dir, "train_log.csv")
            if not os.path.exists(self._csv_path):
                with open(self._csv_path, "w") as f:
                    f.write("iteration,wall_h,sim_steps,wm,wm8,pi,v,ir,gn,surv,sim_r,ep_len,ep_ret,term_frac\n")
        stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
        self.collect(c.rollout.warmup_steps, stats)  # fill the replay buffer
        t_start = time.time() - self._wall_offset
        t_log = time.time()
        agg = {"wm": [], "wm8": [], "pi": [], "v": [], "ir": [], "gn": [], "surv": []}
        policy_start = c.update_loop.wm_only_iters
        if policy_start == 0:
            print("policy updates start at iteration 0", flush=True)
        for local_it in range(c.update_loop.iterations):
            it = self.start_it + local_it
            lr = self.lr_at(it)
            pi_mult = self._pi_mult(it)  # Phase 6 T4: ramps on progress / anneals (default = pi_lr_mult)
            for o in (self.opt_wm, self.opt_pi, self.opt_v):
                for gparam in o.param_groups:
                    val = lr * (pi_mult if o is self.opt_pi else 1.0)
                    if torch.is_tensor(gparam["lr"]):
                        gparam["lr"].fill_(val)
                    else:
                        gparam["lr"] = val
            # Phase 6 (T6): evaluation-guided reset sweep (mirrors instantTrack L1078).
            if self.ep_enabled and it >= c.eprobe.eprobe_start and it % c.eprobe.eprobe_every == 0:
                self._eprobe_burst(it)
            self.step_acc += 1.0 / c.update_loop.utd
            n = int(self.step_acc)
            self.step_acc -= n
            self.collect(n, stats)
            for _ in range(c.update_loop.wm_batches):
                l, e8 = self._g_wm()
            agg["wm"].append(l), agg["wm8"].append(e8)
            if it >= policy_start:
                pl, vl, ir, gn, surv = self._g_pi()
                self._ema_step()
                agg["pi"].append(pl), agg["v"].append(vl), agg["ir"].append(ir), agg["gn"].append(gn), agg["surv"].append(surv)
            if (it + 1) % c.logging.log_every == 0:
                ok = self._log(it, agg, stats, t_log, t_start)
                # Phase 6 T4: arm the progress-triggered LR ramp on the same
                # log-window cadence as instantTrack L1137-1141 (stats still
                # populated here, reset below). No-op when lr_decay_ret == 0.
                self._arm_lr_decay(it, stats)
                t_log = time.time()
                stats = {k: [] for k in stats}
                agg = {k: [] for k in agg}
                if not ok:
                    print(f"NONFINITE_ABORT at it {it + 1}", flush=True)
                    if run_dir:
                        save_checkpoint(self, run_dir, it=it + 1, full=True,
                                        wall_time=time.time() - t_start, light=c.checkpoint.ckpt_light)
                    return 3
            if run_dir:
                self._maybe_save(it + 1, t_start)
        total_it = self.start_it + c.update_loop.iterations
        # final summary line (so short runs emit something)
        if agg["wm"] or stats["r"]:
            self._log(total_it - 1, agg, stats, t_log, t_start)
        if run_dir:
            save_checkpoint(self, run_dir, it=total_it, full=True,
                            wall_time=time.time() - t_start, light=c.checkpoint.ckpt_light)
        print(f"done: {c.update_loop.iterations} iterations, {self.sim_steps} sim steps", flush=True)
        return 0

    @torch.no_grad()
    def evaluate(self, n_episodes: int = 10) -> int:
        """Play/eval: run ``n_episodes`` with the (loaded) policy, report mean normalized return.

        Uses the same ``ep_ret_norm``口径 as ``collect`` (``ep_ret / (ep_step *
        MAX_STEP_REWARD)``). In eval_mode the env does not auto-reset, so ended
        episodes are reset manually to keep collecting until ``n_episodes`` are in.
        """
        c = self.cfg
        env = self.env
        assert env.eval_mode, "evaluate() requires eval_mode (cfg.play=True)"
        rets = []
        while len(rets) < n_episodes:
            o = env.observe()
            fresh = env.ep_step == 0
            self.obs_hist = torch.where(fresh[:, None, None], o.unsqueeze(1).expand_as(self.obs_hist),
                                        torch.cat((self.obs_hist[:, 1:], o.unsqueeze(1)), 1))
            g = self._goal(env.f, env.state()[1])
            a = self.pi(self.obs_hist, g)          # no action noise in eval
            out = env.step(a)
            done = out["done"]
            if bool(done.any()):
                ids = done.nonzero(as_tuple=False).squeeze(-1)
                T = env.ep_step[ids].float()
                rets.extend((env.ep_ret[ids] / (T * R.MAX_STEP_REWARD)).tolist())
                env.reset(ids)
        mean_ret = sum(rets) / max(len(rets), 1)
        print(f"eval: {len(rets)} episodes, mean ep_ret_norm {mean_ret:.4f}", flush=True)
        return 0

    def train(self):
        if self.cfg.eval.play:
            return self.evaluate()
        return self.run()

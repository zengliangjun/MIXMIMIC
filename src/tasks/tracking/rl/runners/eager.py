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
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

import mimicore.mdp_eval as meval  # noqa: F401  (ensures the dual-state glue is importable)
import mimicore.rotations
from mimic.config import cfg_to_dict
from mimicore.buffer import ReplayBuffer
from mimicore.motion import CONTROL_DT
from mimicore.optim import MuonAdam
from mimicore.registry import get_dynamics, get_gradient, register_runner
from mimicore.state import inv_dim, unflatten_state
from tasks.tracking.config.g1 import apply_term_overrides, build_g1_runtime
from tasks.tracking.mirror import Mirror
from tasks.tracking.mdp import rewards as R
from tasks.tracking.rl.checkpoint import (
    assert_resume_compatible,
    load_checkpoint,
    load_into_runner,
    save_checkpoint,
)
from tasks.tracking.rl.env import TrackingSim
from tasks.tracking.rl.nets import Critic, Policy, WorldModel, policy_ref_skip_cfg
from tasks.tracking.rl.runners import ema, lr_sched
from tasks.tracking.rl.runners.eprobe import EprobeMixin
from tasks.tracking.rl.runners.policy_trainer import PolicyTrainer, reward_term
from tasks.tracking.rl.runners.wm_trainer import WorldModelTrainer


@register_runner("eager")
class EagerRunner(EprobeMixin):
    """Eager (non-graph) SuperMimic training loop on a single device.

    The eprobe methods are contributed by :class:`EprobeMixin`
    (``runners/eprobe.py``); the LR-schedule math, EMA math, and the WM / policy
    update bodies live in sibling modules (``lr_sched`` / ``ema`` /
    ``wm_trainer`` / ``policy_trainer``). This class is the thin orchestrator: it
    owns the runtime state (nets / opts / env / buffer) and the train loop, and
    keeps one-line delegating methods so the stable surface used by tests,
    checkpoints, and :class:`CUDAGraphRunner` is unchanged.
    """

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
        # update bodies live in focused trainer components (back-reference to this runner);
        # the methods above are thin delegates so the test/checkpoint/subclass surface is stable.
        self.wm_trainer = WorldModelTrainer(self)
        self.policy_trainer = PolicyTrainer(self)

    # ------------------------------------------------------------------ helpers
    # LR-schedule math lives in runners.lr_sched (pure functions over cfg + decay_at).
    def lr_at(self, it: int) -> float:
        return lr_sched.lr_at(self.cfg, it)

    def _pi_mult(self, it: int) -> float:
        return lr_sched.pi_mult(self.cfg, self.decay_at, it)

    def _arm_lr_decay(self, it: int, stats: dict) -> None:
        lr_sched.arm_lr_decay(self.cfg, self, it, stats)

    # eprobe methods (_eprobe_setup / _select / _sweep_eager / _burst / _finish)
    # are contributed by EprobeMixin (runners/eprobe.py); their state (ep_fail /
    # ep_tile_score / ep_next / penv / ...) stays on self so checkpoint.py and
    # tests/test_eprobe.py keep reading/writing runner attributes unchanged.

    @staticmethod
    def _ema_lerp_weight(pi_ema: float, actor_ema_warmup: bool, n: int) -> float:
        return ema.ema_lerp_weight(pi_ema, actor_ema_warmup, n)

    @torch.no_grad()
    def _ema_step(self):
        ema.ema_step(self.pi_avg, self.pi, self.cfg)

    # ---- WM / policy helper math lives in wm_trainer / policy_trainer (back-ref: self.r).
    #      Thin delegates keep the instance surface stable for tests, collect(), eprobe, CUDAGraphRunner.
    def _wm_norm_data(self, S0, S1, a, a_prev, xi):
        return self.wm_trainer._wm_norm_data(S0, S1, a, a_prev, xi)

    @staticmethod
    def _critic_feature_slice(X, critic_pre_state):
        """Select the critic regression features from the (HZ+1, B, D) state-feature stack X.

        Phase 10 (T2): ``targets[t]`` (from ``_gae_targets``) estimates the return from the
        pre-state of transition t. With ``critic_pre_state=True`` (default) the critic is fit
        on the pre-state features ``X[:-1]``; with ``False`` it is fit on the post-state
        features ``X[1:]`` — mirroring NablaMimic ``cobs_pre`` vs ``cobs``.
        """
        return X[:-1] if critic_pre_state else X[1:]

    def _goal(self, f, R):
        return self.policy_trainer._goal(f, R)

    def _imag_step(self, *args, **kwargs):
        return self.policy_trainer._imag_step(*args, **kwargs)

    def _reward_term(self, S, f, a, a_prev):
        # reads self.mdp / self.cfg directly (NOT self.policy_trainer) so the
        # duck-typed stubs in tests/test_term_penalty_equiv.py (carrying only
        # .mdp + .cfg, calling this as an unbound method) keep working.
        return reward_term(self.mdp, self.cfg, S, f, a, a_prev)

    def _critic_input(self, *args, **kwargs):
        return self.policy_trainer._critic_input(*args, **kwargs)

    # ------------------------------------------------------------------ updates
    # WM update body lives in wm_trainer; policy + critic bodies in policy_trainer.
    # These delegates stay as real bound methods so CUDAGraphRunner can wrap them in
    # Graphed and tests can call runner.wm_update() / runner.policy_update() directly.
    def wm_update(self):
        return self.wm_trainer.update()

    def sample_valid_starts(self, B: int):
        return self.policy_trainer.sample_valid_starts(B)

    def policy_update(self):
        return self.policy_trainer.update()

    def critic_fit(self, X, rews, dones):
        return self.policy_trainer.critic_fit(X, rews, dones)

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

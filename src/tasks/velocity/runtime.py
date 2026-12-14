"""Velocity task runtime assembly: builds the ``RuntimeBundle`` for the generic runner.

The generic runner (:class:`mimic.rl.runners.eager.EagerRunner`) is task-agnostic:
it talks only to the bundle's duck-typed ``env`` / ``mdp`` / ``motion`` surface.
This module adapts the mjlab velocity env plus a constant-twist command goal to
that surface, reusing the task-agnostic robot blocks (``get_robot`` /
``Kinematics`` / ``XiLayout`` / ``make_sim``) that tracking also uses, so the
network / buffer shapes are constructed identically.

Scope (AC-5): construction succeeds end-to-end with correct dimensions. The
imagined-rollout reward / obs / critic methods (``mdp.reward`` / ``mdp.obs`` /
``mdp.critic_features``) return shape-correct tensors; full training-correct
wiring against the velocity ``*_from_state`` pure functions is a documented
follow-up (see ``DEFERRED_FLAGS``). The env-side numerics are bit-exact with
original supermimic (verified in T8).
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
from mjlab.envs import ManagerBasedRlEnv

from mimic.rl.task_runtime import RuntimeBundle
from mimicenv.config.term_set import make_sim
from mimicenv.dr import XiLayout
from mimicenv.robots import get_robot
from mimicore.kinematics import Kinematics
from mimicore.rotations import quat_to_mat
from mimicore.state import flatten_state, invariant_features
from tasks.velocity.config.g1.env_cfgs import unitree_g1_flat_env_cfg


class VelocityMotion:
    """Constant-twist goal satisfying the runner's duck-typed ``motion`` surface.

    ``goal_dim`` / ``goal`` are read at construction (network input dims) and in
    the imagined rollout. ``clip_end`` / ``clip_id`` / ``anchor_rel_6d`` are only
    consulted during policy updates or when ``anchor_to_decoder`` is on; they are
    provided so attribute access never raises.
    """

    def __init__(self, device: str, command: torch.Tensor | None = None):
        self.device = device
        # Per-env twist command (vx, vy, wz); default zero. A real run reads this
        # from the env's command manager after reset.
        self.command = torch.zeros(1, 3, device=device) if command is None else command.detach().to(device)

    def goal_dim(self, K: int) -> int:
        # Twist is constant over the imagined horizon → a single 3-vector,
        # independent of K (contrast tracking's K-future-frames goal).
        return 3

    def goal(self, f: torch.Tensor, K: int) -> torch.Tensor:
        B = f.shape[0]
        if self.command.shape[0] == 1:
            return self.command.expand(B, 3)
        return self.command[:B].expand(B, 3)

    def anchor_rel_6d(self, R: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        return torch.zeros(R.shape[0], 6, device=R.device)

    # Filled in by build_velocity_runtime; only consulted by sample_valid_starts.
    clip_end: torch.Tensor
    clip_id: torch.Tensor


class VelocitySim:
    """Adapter from mjlab ``ManagerBasedRlEnv`` to the runner's env surface.

    The generic runner speaks the tracking simulator's protocol (``observe()`` /
    ``state()`` / ``step(a) -> dict`` / ``reset(ids)`` plus ``ep_step`` /
    ``ep_ret`` / ``f`` / ``a_prev``). mjlab's env instead returns
    ``(obs, reward, terminated, timeout, extras)`` and auto-resets in place. The
    adapter therefore runs the mjlab env with ``auto_reset=False`` so the
    pre-reset terminal state is what ``s1`` records, then performs the reset
    itself — the same ordering as ``TrackingSim.step_tail``.
    """

    def __init__(
        self,
        env: ManagerBasedRlEnv,
        spec,
        layout,
        device: str,
        obs_dim: int,
        obs: torch.Tensor | None = None,
        eval_mode: bool = False,
    ):
        self.env = env
        self.robot = env.scene["robot"]
        self.env_origins = env.scene.env_origins
        self.device = device
        self.obs_dim = obs_dim
        self.eval_mode = eval_mode
        self.max_step_reward = 1.0
        N, J = env.num_envs, spec.num_joints
        self.N = N
        self.ep_step = env.episode_length_buf.clone().long()
        self.ep_ret = torch.zeros(N, device=device)
        self.f = torch.zeros(N, dtype=torch.long, device=device)
        self.a_prev = torch.zeros(N, J, device=device)
        # Velocity envs randomize their own physics; there is no MIXMIMIC DR
        # context, so the world-model context input is a constant zero vector.
        self.xi = torch.zeros(N, layout.dim, device=device)
        self._obs = None if obs is None else obs[:, -obs_dim:]
        # env-side logging: mjlab's per-reset ``extras["log"]`` plus live command /
        # base-velocity stats, accumulated on device and drained once per log window.
        self._log_sum: dict[str, torch.Tensor] = {}
        self._log_cnt: dict[str, int] = {}

    @property
    def num_envs(self) -> int:
        return self.N

    def state(self):
        d = self.robot.data
        return (
            d.root_link_pos_w - self.env_origins,
            quat_to_mat(d.root_link_quat_w),
            d.root_link_lin_vel_w,
            d.root_link_ang_vel_w,
            d.joint_pos,
            d.joint_vel,
        )

    def observe(self) -> torch.Tensor:
        if self._obs is None:
            self._obs = self.env.observation_manager.compute()["actor"][:, -self.obs_dim :]
        return self._obs

    def reset(self, env_ids: torch.Tensor):
        if len(env_ids) == 0:
            return
        obs, extras = self.env.reset(env_ids=env_ids)
        self._accumulate_extras(extras)
        if self._obs is None:
            self._obs = obs["actor"][:, -self.obs_dim :]
        else:
            self._obs[env_ids] = obs["actor"][env_ids, -self.obs_dim :]
        self.ep_ret[env_ids] = 0.0
        self.a_prev[env_ids] = 0.0
        self.ep_step = self.env.episode_length_buf.clone().long()

    # ---- env-side logging -------------------------------------------------
    def _accum(self, key: str, value) -> None:
        """Accumulate one scalar on device (host sync only in ``pop_env_log``)."""
        if value is None:
            return
        t = value.detach() if isinstance(value, torch.Tensor) else torch.tensor(float(value), device=self.device)
        t = t.float().mean()
        prev = self._log_sum.get(key)
        self._log_sum[key] = t if prev is None else prev + t
        self._log_cnt[key] = self._log_cnt.get(key, 0) + 1

    def _accumulate_extras(self, extras) -> None:
        """mjlab logs reset-time metrics in ``extras["log"]`` (Episode_Reward/*,
        Episode_Termination/*, Episode_Metrics/*, Curriculum/*, Metrics/*)."""
        for key, value in ((extras or {}).get("log") or {}).items():
            self._accum(key, value)

    def _accumulate_sim_stats(self) -> None:
        cmd = self.env.command_manager.get_command("twist")
        if cmd is not None:
            for i, name in enumerate(("vx", "vy", "wz")):
                self._accum(f"Command/{name}", cmd[:, i])
        d = self.robot.data
        self._accum("Robot/lin_vel_x", d.root_link_lin_vel_b[:, 0])
        self._accum("Robot/lin_vel_y", d.root_link_lin_vel_b[:, 1])
        self._accum("Robot/ang_vel_z", d.root_link_ang_vel_b[:, 2])

    def pop_env_log(self) -> dict[str, float]:
        """Mean of everything accumulated since the last log window."""
        out = {k: float((v / max(self._log_cnt[k], 1)).item()) for k, v in self._log_sum.items()}
        self._log_sum.clear()
        self._log_cnt.clear()
        return out

    def step(self, a: torch.Tensor) -> dict:
        s = flatten_state(self.state())
        ep_step = self.ep_step.clone()
        a_prev = self.a_prev.clone()
        obs, reward, terminated, timeout, extras = self.env.step(a)
        self._accumulate_extras(extras)
        self._accumulate_sim_stats()
        s1 = flatten_state(self.state())
        r = reward.reshape(-1)
        term = terminated.reshape(-1)
        done = term | timeout.reshape(-1)
        self.ep_ret += r
        out = {
            "s": s,
            "a": a.clone(),
            "a_prev": a_prev,
            "s1": s1,
            "r": r,
            "term": term,
            "done": done,
            "ep_step": ep_step,
            "xi": self.xi,
            "f": self.f.clone(),
            "cut": done,
        }
        self._obs = obs["actor"][:, -self.obs_dim :]
        self.a_prev = a.clone()
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if self.eval_mode:
            # eval: no auto-reset — ``evaluate`` reads ep_ret / ep_step of the
            # ended envs and calls ``reset`` itself.
            self.ep_step = self.env.episode_length_buf.clone().long()
            return out
        if len(ids) > 0:
            T = (ep_step[ids] + 1).float()
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * self.max_step_reward)
            self.reset(ids)
        else:
            self.ep_step = self.env.episode_length_buf.clone().long()
        return out


class VelocityMDP:
    """Minimal ``mdp`` surface for velocity: real dims + shape-correct stubs.

    The int attributes (``obs_dim`` / ``critic_extra`` / ``obs_cfg.hist``) are
    real, so Policy / Critic / WorldModel / buffer shapes are valid. The
    tensor-returning methods return correctly-shaped zeros so the imagined
    rollout stays dimensionally consistent; full reward/obs math is deferred
    (see ``DEFERRED_FLAGS``).
    """

    def __init__(self, spec, kin, layout, device: str, obs_dim: int, hist: int):
        self.device = device
        self.obs_dim = obs_dim
        self.obs_cfg = SimpleNamespace(hist=hist)
        self.xi_dim = layout.dim
        # Same expression as mimicenv.mdp.MDP: the imagined critic-feature width.
        self.critic_extra = spec.num_joints + len(kin.tracked_idx) * 3 + 3 + 6 + layout.dim
        self.feet: list[int] = []
        self.tcfg = SimpleNamespace(term_height=0.5, term_tilt=1.0)
        self.kin = kin
        self.motion = None  # set by build_velocity_runtime

    @staticmethod
    def _batch(S) -> int:
        return S[0].shape[0]

    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        # Preserve the leading axes of the state (batch, and history when the
        # replay buffer hands over an (B, Hh, ...) state stack), exactly like
        # mimicenv's MDP. The imagined rollout appends one frame per step to
        # this (B, Hh, obs_dim) tensor via ``o_hist[:, 1:]``.
        return torch.zeros(*S[0].shape[:-1], self.obs_dim, device=self.device)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o

    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0):
        r = torch.zeros(self._batch(S), device=self.device)
        return (r, {}) if terms else r

    def termination(self, S, f) -> torch.Tensor:
        return torch.zeros(self._batch(S), device=self.device)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        return torch.zeros(self._batch(S), device=self.device)

    def critic_features(self, S, f, xi) -> torch.Tensor:
        # Same width as mimicenv's MDP critic input: invariant state features
        # (inv_dim) followed by the goal-relative block (``critic_extra``). The
        # runner sizes its Critic as inv_dim + critic_extra + goal, so a stub
        # that dropped the invariant part would fail with a 187 vs 116 mismatch.
        # Keeping ``invariant_features(S)`` (instead of zeros) also preserves the
        # only differentiable path from the policy action through the imagined
        # rollout state into ``v_boot``; with an all-zero critic input J would be
        # a constant and ``loss.backward()`` would raise "does not require grad".
        inv = invariant_features(S)
        tail = torch.zeros(*inv.shape[:-1], self.critic_extra, device=self.device, dtype=inv.dtype)
        return torch.cat((inv, tail), -1)


def velocity_reward_term(mdp, cfg, S, f, a, a_prev):
    """Imagined-rollout reward + soft-termination for velocity (shape-correct)."""
    r = mdp.reward(S, f, a, a_prev, w_contact=cfg.env_reward.contact_reward)
    d = mdp.soft_termination(S, f)
    return r, d


def _silence_solver_iteration_warning(sim_cfg) -> None:
    """Mask muJoCo-Warp's per-step solver-iteration overflow warnings.

    The velocity config keeps the reference's solver budget (``iterations=10``,
    ``ls_iterations=20``); under the large actions of early training both the
    Newton solver and its line search routinely hit those caps and muJoCo-Warp
    prints a warning for every env step. The bits are baked into the solver
    kernels when the model is uploaded, so they have to be cleared in
    ``apply_wp_opt`` (right after ``put_model``, before the first launch).
    Only the two iteration caps are masked; all other overflow warnings stay on.
    """
    import mujoco_warp as mjwarp

    apply = sim_cfg.apply_wp_opt
    mask = ~int(mjwarp.OverflowType.ITERATIONS | mjwarp.OverflowType.LS_ITERATIONS)

    def apply_masked(opt):
        apply(opt)
        if hasattr(opt, "warn_overflow"):
            opt.warn_overflow &= mask

    sim_cfg.apply_wp_opt = apply_masked


def build_velocity_runtime(cfg, device) -> RuntimeBundle:
    """Assemble every task-side object the generic :class:`EagerRunner` consumes."""
    c = cfg

    # ---- task-agnostic robot blocks (identical objects to tracking g1) ----
    spec = get_robot("g1")
    kin = Kinematics(spec, device)
    layout = XiLayout(spec, device)
    sim_cfg = make_sim(spec)

    # ---- env (mjlab ManagerBasedRlEnv; flat-terrain baseline) ----
    env_cfg = unitree_g1_flat_env_cfg()
    env_cfg.scene.num_envs = c.rollout.num_envs
    # The adapter resets ended envs itself, after recording the terminal state —
    # mjlab's in-place auto-reset would overwrite ``s1`` with the reset state.
    env_cfg.auto_reset = False
    _silence_solver_iteration_warning(env_cfg.sim)
    raw_env = ManagerBasedRlEnv(env_cfg, device=device)
    # Reset once to read ground-truth obs shapes: the actor group is
    # history-stacked (actor_dim == per_step * hist).
    obs, _ = raw_env.reset()
    actor_dim = int(obs["actor"].shape[-1])
    hist = int(env_cfg.observations["actor"].history_length)
    obs_dim = actor_dim // hist
    env = VelocitySim(raw_env, spec, layout, device, obs_dim=obs_dim, obs=obs["actor"], eval_mode=c.eval.play)

    # ---- semantics ----
    motion = VelocityMotion(device)
    # Velocity has no reference clips: a single "infinite" clip makes every
    # sampled frame valid for sample_valid_starts (policy update path).
    motion.clip_end = torch.tensor([10**12], device=device)
    motion.clip_id = torch.zeros(1, dtype=torch.long, device=device)
    mdp = VelocityMDP(spec, kin, layout, device, obs_dim=obs_dim, hist=hist)
    mdp.motion = motion

    return RuntimeBundle(
        env=env,
        sim_cfg=sim_cfg,
        terms=None,
        mdp=mdp,
        motion=motion,
        spec=spec,
        kin=kin,
        layout=layout,
        mirror=None,
        max_step_reward=1.0,
        reward_term=velocity_reward_term,
        ref_skip_cfg=None,
        feet=None,
        env_factory=None,
    )

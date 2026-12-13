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
        self.command = (
            torch.zeros(1, 3, device=device) if command is None else command.detach().to(device)
        )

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
        return torch.zeros(self._batch(S), self.obs_dim, device=self.device)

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
        return torch.zeros(self._batch(S), self.critic_extra, device=self.device)


def velocity_reward_term(mdp, cfg, S, f, a, a_prev):
    """Imagined-rollout reward + soft-termination for velocity (shape-correct)."""
    r = mdp.reward(S, f, a, a_prev, w_contact=cfg.env_reward.contact_reward)
    d = mdp.soft_termination(S, f)
    return r, d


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
    env = ManagerBasedRlEnv(env_cfg, device=device)
    # Reset once to read ground-truth obs shapes: the actor group is
    # history-stacked (actor_dim == per_step * hist).
    obs, _ = env.reset()
    actor_dim = int(obs["actor"].shape[-1])
    hist = int(env_cfg.observations["actor"].history_length)
    obs_dim = actor_dim // hist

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

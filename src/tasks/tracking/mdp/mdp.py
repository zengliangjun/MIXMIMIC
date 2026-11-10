"""Stateful MDP holder for the tracking task, migrated from instantTrack ``mdp.MDP``.

This is the runtime-side object consumed by the imagined-rollout path
(:class:`tasks.tracking.rl.runner.EagerRunner`) and the sensing pipeline
(:class:`tasks.tracking.rl.env.TrackingSim` builds it via ``build_g1_runtime``).
It holds the robot kinematics, reference motion, default posture, the sim-context
dimension, the (mutable) reward cfg, and the cached observation-noise / soft-joint
bounds, and exposes ``obs`` / ``add_noise`` / ``reward`` / ``termination`` /
``soft_termination`` / ``critic_features``.

The reward / observation / termination / critic math lives in the pure functions of
:mod:`tasks.tracking.mdp.{observations,rewards,terminations}` (the same definitions
that label simulator transitions), so the imagined and simulator paths are
numerically isomorphic — the dual-state contract. ``reward`` additionally re-attaches
the InstantTrack contact branch (``w_contact > 0``) so presets that opt into the
contact reward stay bit-exact with the instantTrack reference.

Three implicit contracts are preserved (guarded by ``tests/test_term_overrides.py``
and ``tests/test_cudagraph.py``):

* ``cfg`` is a **mutable** (non-frozen) :class:`RewardCfg` — ``apply_term_overrides``
  mutates its fields in place with ``setattr``;
* ``tcfg`` is a **mutable** (non-frozen) termination cfg read by ``termination`` /
  ``soft_termination``; ``apply_term_overrides`` mirrors termination-threshold
  overrides (``term_height`` / ``term_tilt``) onto it (imagined path) and onto
  ``terms.tcfg`` (sim path) to preserve the dual-state contract;
* ``soft_lo`` / ``soft_hi`` are plain attributes refreshed by ``apply_term_overrides``
  when ``soft_limit_factor`` moves;
* ``feet`` is a writable plain attribute (a list of tracked-body indices, overwritten
  with a device long tensor during CUDA-graph capture).
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from mimicore.motion import CONTROL_DT
from mimicore.sensing import SensingCfg, obs_noise
from mimicore.state import obs_dim as state_obs_dim
from mimicore.state import obs_scale

import mimicore.mdp_eval as meval
from tasks.tracking.mdp import observations as O
from tasks.tracking.mdp import rewards as rwd
from tasks.tracking.mdp import terminations as T

# Single source of truth for the reward cfg (non-frozen — see RewardCfg docstring).
RewardCfg = rwd.RewardCfg

__all__ = ["MDP", "RewardCfg"]


class MDP:
    def __init__(self, kin, motion, default_q: torch.Tensor, xi_dim: int,
                 sensing: SensingCfg | None = None, cfg: RewardCfg | None = None,
                 tcfg=None):
        if sensing is None:
            sensing = SensingCfg()
        if cfg is None:
            cfg = RewardCfg()  # NOTE: shared default singleton; callers pass a fresh cfg
        if tcfg is None:
            # Lazy import to avoid a tasks.tracking.mdp <-> config.g1.env_cfg cycle:
            # env_cfg imports tasks.tracking.mdp.rewards at module load, while this
            # module is imported by tasks.tracking.mdp.__init__ (which loads first).
            from tasks.tracking.config.g1.env_cfg import TerminationsCfg
            tcfg = TerminationsCfg()
        self.kin, self.motion, self.cfg, self.tcfg = kin, motion, cfg, tcfg
        self.default_q = default_q
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        self.soft_lo = mid - half * cfg.soft_limit_factor
        self.soft_hi = mid + half * cfg.soft_limit_factor
        dev = default_q.device
        J = default_q.shape[0]
        self.num_j = J
        self.obs_dim, self.xi_dim = state_obs_dim(J), xi_dim
        self.critic_extra = J + len(kin.tracked_idx) * 3 + 3 + 6 + self.xi_dim
        self.obs_noise = obs_noise(sensing, J).to(dev)
        self.obs_scale = obs_scale(J).to(dev)
        # InstantTrack contact reward (training only): tracked-body indices of the feet,
        # set by the trainer; overwritten with a device tensor under CUDA-graph capture.
        self.feet: list[int] = []
        # Cached reward-term cfg holders (params close over self.cfg by reference, so
        # in-place cfg mutations from apply_term_overrides are visible here).
        self._reward_terms = {
            "track": SimpleNamespace(func=rwd.track, params={"kin": kin, "cfg": cfg}),
            "e_body_pos": SimpleNamespace(func=rwd.e_body_pos, params={"kin": kin}),
            "e_body_ori": SimpleNamespace(func=rwd.e_body_ori, params={"kin": kin}),
            "e_root_pos": SimpleNamespace(func=rwd.e_root_pos, params={"kin": kin}),
            "action_rate": SimpleNamespace(func=rwd.action_rate, params={}),
            "joint_limit": SimpleNamespace(func=rwd.joint_limit, params={"kin": kin, "cfg": cfg}),
        }

    # ---------------- observation ----------------
    def obs(self, S, a_prev, xi, f) -> torch.Tensor:
        """Noise-free proprioceptive observation (+ reference-relative root orientation)."""
        m = self.motion
        kw = dict(a=a_prev, a_prev=a_prev, xi=xi)
        return torch.cat((
            O.joint_pos_rel(S, m, f, default_q=self.default_q, **kw),
            O.joint_vel(S, m, f, **kw),
            O.ang_vel_body(S, m, f, **kw),
            O.gravity_body(S, m, f, **kw),
            O.prev_action(S, m, f, **kw),
            O.root_ori_6d(S, m, f, **kw),
        ), -1)

    def add_noise(self, o: torch.Tensor) -> torch.Tensor:
        return o + (2 * torch.rand_like(o) - 1) * self.obs_noise

    # ---------------- reward / termination ----------------
    def reward(self, S, f, a, a_prev, terms: bool = False, w_contact: float = 0.0):
        """Per-step reward (already multiplied by dt) comparing S with reference frame f.

        The track / action-rate / joint-limit part is delegated to the dual-state term
        functions (identical to the simulator's label). ``w_contact`` > 0 re-attaches
        the InstantTrack contact term: a smooth foot-contact indicator matched to the
        reference's contact state, plus low horizontal foot speed while the reference
        foot is down. Evaluation keeps ``w_contact = 0`` (the paper's reward).
        """
        motion, cfg = self.motion, self.cfg
        tv = meval.eval_terms(self._reward_terms, S, motion, f, a=a, a_prev=a_prev, xi=None)
        r = meval.aggregate_reward(tv, rwd.reward_weights(cfg))
        if w_contact > 0:
            kin = self.kin
            p, Rm, v, w, q, qd = S
            bp, _, bv, _ = kin.forward(p, Rm, v, w, q, qd)
            fz = bp[..., self.feet, 2]
            rz = motion.body_p[f][..., self.feet, 2]
            c_sim = torch.sigmoid((rwd.CONTACT_Z - fz) / 0.005)
            rc = getattr(motion, "ref_contact", None)  # MotionLib.set_ref_contact (--ref_contact_fix), else the fixed 4.5 cm
            c_ref = rc[f] if rc is not None else (rz < rwd.CONTACT_Z).float()
            slip = (bv[..., self.feet, :2] ** 2).sum(-1)
            r_contact = (1 - (c_sim - c_ref) ** 2) + c_ref * torch.exp(-slip / 0.3 ** 2)
            r = r + w_contact * r_contact.mean(-1) * CONTROL_DT
        if terms:
            return r, tv
        return r

    def termination(self, S, f) -> torch.Tensor:
        return T.bad_pose(S, self.motion, f, a=None, a_prev=None, xi=None, tcfg=self.tcfg)

    def soft_termination(self, S, f, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        return T.soft(S, self.motion, f, a=None, a_prev=None, xi=None, tcfg=self.tcfg, tz=tz, tt=tt)

    def critic_features(self, S, f, xi) -> torch.Tensor:
        return O.critic_features(S, self.motion, f, a=None, a_prev=None, xi=xi, kin=self.kin)

"""Dual-state reward terms for the tracking task, extracted from instantTrack ``mdp.MDP.reward``.

Each term is a pure function ``func(S, motion, f, *, a, a_prev, xi, **params)`` so
the same definition labels simulator transitions and imagined rollouts. The shared
tracked-body geometry is recomputed inside each term (deterministic given identical
inputs, hence bit-exact); Phase 1 may introduce a shared context cache.

The logged term values reproduce ``MDP.reward(..., terms=True)`` exactly:
``track`` is pre-multiplied by CONTROL_DT while ``action_rate`` / ``joint_limit``
are raw. :func:`reward_weights` folds CONTROL_DT into the penalty weights so that
``aggregate_reward(eval_terms(...), reward_weights(cfg))`` equals ``MDP.reward``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from mimicore.motion import CONTROL_DT
from mimicore.rotations import mm3, mv3, rot_angle_sq, yaw_mat

CONTACT_Z = 0.045  # ankle-roll origin contact height (paper's fixed 4.5 cm)
# Per-step reward upper bound: 4 tracked-body terms at weight 1.0 + 2 root terms at 0.5, all × dt.
# Used by TrackingSim to normalize per-bin returns (SuperMimic Appendix D.1).
MAX_STEP_REWARD = (4 * 1.0 + 2 * 0.5) * CONTROL_DT


@dataclass
class RewardCfg:
    """Reward weights / stds — defaults copied verbatim from instantTrack ``mdp.RewardCfg``.

    Non-frozen on purpose: the imagined reward path (:class:`tasks.tracking.mdp.mdp.MDP`)
    reads ``mdp.cfg`` fields directly and :func:`apply_term_overrides` mutates them in
    place with ``setattr`` to mirror overrides onto the sim path. Field values still
    equal the instantTrack defaults byte-for-byte.

    Termination thresholds (``term_height`` / ``term_tilt``) were extracted to
    :class:`tasks.tracking.config.g1.env_cfg.TerminationsCfg` in Phase 7 (T5); this
    cfg carries reward terms only.
    """

    body_pos_std: float = 0.3
    body_ori_std: float = 0.4
    body_linvel_std: float = 1.0
    body_angvel_std: float = 3.14
    root_pos_std: float = 0.3
    root_ori_std: float = 0.4
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    soft_limit_factor: float = 0.9


def _track_geometry(S, motion, f, kin):
    """Tracked-body poses of S and the reference re-anchored to S's root (xy + yaw)."""
    p, R, v, w, q, qd = S
    bp, bR, bv, bw = kin.forward(p, R, v, w, q, qd)
    rp, rR = motion.root_p[f], motion.root_R[f]
    dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), motion.body_p[f] - rp.unsqueeze(-2))
    ref_bR = mm3(dR.unsqueeze(-3), motion.body_R[f])
    return bp, bR, bv, bw, rp, rR, ref_bp, ref_bR


def track(S, motion, f, *, a, a_prev, xi, kin, cfg, **_):
    """Tracking reward (sum of six exponential terms), already × CONTROL_DT."""
    bp, bR, bv, bw, rp, rR, ref_bp, ref_bR = _track_geometry(S, motion, f, kin)
    p, R = S[0], S[1]
    c = cfg
    e_pos = ((ref_bp - bp) ** 2).sum(-1).mean(-1)
    e_ori = rot_angle_sq(ref_bR, bR).mean(-1)
    e_lv = ((motion.body_v[f] - bv) ** 2).sum(-1).mean(-1)
    e_av = ((motion.body_w[f] - bw) ** 2).sum(-1).mean(-1)
    e_rp = ((rp - p) ** 2).sum(-1)
    e_ro = rot_angle_sq(rR, R)
    r_track = (
        torch.exp(-e_pos / c.body_pos_std**2)
        + torch.exp(-e_ori / c.body_ori_std**2)
        + torch.exp(-e_lv / c.body_linvel_std**2)
        + torch.exp(-e_av / c.body_angvel_std**2)
        + 0.5 * torch.exp(-e_rp / c.root_pos_std**2)
        + 0.5 * torch.exp(-e_ro / c.root_ori_std**2)
    )
    return r_track * CONTROL_DT


def e_body_pos(S, motion, f, *, a, a_prev, xi, kin, **_):
    bp, _, _, _, _, _, ref_bp, _ = _track_geometry(S, motion, f, kin)
    return ((ref_bp - bp) ** 2).sum(-1).mean(-1)


def e_body_ori(S, motion, f, *, a, a_prev, xi, kin, **_):
    _, bR, _, _, _, _, _, ref_bR = _track_geometry(S, motion, f, kin)
    return rot_angle_sq(ref_bR, bR).mean(-1)


def e_root_pos(S, motion, f, *, a, a_prev, xi, kin, **_):
    _, _, _, _, rp, _, _, _ = _track_geometry(S, motion, f, kin)
    return ((rp - S[0]) ** 2).sum(-1)


def action_rate(S, motion, f, *, a, a_prev, xi, **_):
    return ((a - a_prev) ** 2).sum(-1)


def joint_limit(S, motion, f, *, a, a_prev, xi, kin, cfg, **_):
    q = S[4]
    mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
    soft_lo = mid - half * cfg.soft_limit_factor
    soft_hi = mid + half * cfg.soft_limit_factor
    return (torch.relu(q - soft_hi) + torch.relu(soft_lo - q)).sum(-1)


def termination_penalty(e_z, e_tilt, term_penalty, term_height, term_tilt, dt=CONTROL_DT):
    """Smooth termination penalty added to the imagined-rollout reward (Phase 10 / AC-2).

    Mirrors NablaMimic ``train.termination_penalty``::

        -W * dt * [ (relu(dz - DZ0) / (term_height - DZ0))^2
                  + (relu(dtilt - DTILT0) / (term_tilt - DTILT0))^2 ]

    where ``dz = e_z`` and ``dtilt = e_tilt`` are the root height / tilt errors vs the
    reference (see :func:`tasks.tracking.mdp.terminations.hazard_margins`).
    ``term_penalty`` is the 3-tuple ``(W, DZ0, DTILT0)`` or ``None``; ``None`` returns a
    zero tensor (no-op) so the default-off path is byte-identical. Training-objective
    only — wired in ``EagerRunner._reward_term``; the eval / play reward is unaffected.
    """
    if term_penalty is None:
        return torch.zeros_like(e_z)
    w, dz0, dg0 = term_penalty
    pen = ((torch.relu(e_z - dz0) / (term_height - dz0)) ** 2
           + (torch.relu(e_tilt - dg0) / (term_tilt - dg0)) ** 2)
    return -w * dt * pen


def reward_weights(cfg: RewardCfg) -> dict:
    """Weights for :func:`mimicore.mdp_eval.aggregate_reward`.

    ``track`` already carries CONTROL_DT (weight 1); the penalties get CONTROL_DT
    folded into their weight so the weighted sum equals ``MDP.reward`` exactly.
    """
    return {
        "track": 1.0,
        "action_rate": cfg.w_action_rate * CONTROL_DT,
        "joint_limit": cfg.w_joint_limit * CONTROL_DT,
    }

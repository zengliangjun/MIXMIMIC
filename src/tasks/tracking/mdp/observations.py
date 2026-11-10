"""Dual-state observation & critic-feature terms, extracted from instantTrack ``mdp.MDP``.

The policy observation is assembled from six sub-terms (mjlab-style composition) in
the exact order of ``MDP.obs``, so :func:`assemble_obs` reproduces it bit-for-bit.
``critic_features`` is kept as one term (it is already a single conceptual unit)
and matches ``MDP.critic_features``.
"""

from __future__ import annotations

import torch

from mimicore.rotations import mat_to_6d, mm3, mv3, yaw_mat
from mimicore.state import invariant_features


def joint_pos_rel(S, motion, f, *, a, a_prev, xi, default_q, **_):
    q = S[4]
    dq0 = xi[..., 1 : 1 + q.shape[-1]]  # joint-offset slice of the sim context xi
    return q - default_q - dq0


def joint_vel(S, motion, f, *, a, a_prev, xi, **_):
    return S[5]


def ang_vel_body(S, motion, f, *, a, a_prev, xi, **_):
    R, w = S[1], S[3]
    return mv3(R.transpose(-1, -2), w)


def gravity_body(S, motion, f, *, a, a_prev, xi, **_):
    return -S[1][..., 2, :]  # R^T (0, 0, -1)


def prev_action(S, motion, f, *, a, a_prev, xi, **_):
    return a_prev


def root_ori_6d(S, motion, f, *, a, a_prev, xi, **_):
    R = S[1]
    return mat_to_6d(mm3(R.transpose(-1, -2), motion.root_R[f]))


# Order matches instantTrack ``MDP.obs`` exactly:
#   (q-default_q-dq0, qd, body ang vel, gravity, a_prev, root-relative 6D ori)
OBS_TERMS: tuple[str, ...] = (
    "joint_pos_rel",
    "joint_vel",
    "ang_vel_body",
    "gravity_body",
    "prev_action",
    "root_ori_6d",
)


def assemble_obs(terms: dict) -> torch.Tensor:
    return torch.cat([terms[k] for k in OBS_TERMS], -1)


def critic_features(S, motion, f, *, a, a_prev, xi, kin, **_):
    """Critic input: invariant state + goal-relative errors + sim context (matches MDP.critic_features)."""
    m = motion
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Ht = H.transpose(-1, -2)
    rp, rR = m.root_p[f], m.root_R[f]
    bp = kin.forward(p, R, v, w, q, qd)[0]
    dR = yaw_mat(mm3(R, rR.transpose(-1, -2)))
    anchor = torch.cat((p[..., :2], rp[..., 2:3]), -1)
    ref_bp = anchor.unsqueeze(-2) + mv3(dR.unsqueeze(-3), m.body_p[f] - rp.unsqueeze(-2))
    e_body = mv3(Ht.unsqueeze(-3), ref_bp - bp).flatten(-2)
    e_root = mv3(Ht, rp - p)
    rel = mat_to_6d(mm3(R.transpose(-1, -2), rR))
    return torch.cat((invariant_features(S), m.q[f] - q, e_body, e_root, rel, xi), -1)

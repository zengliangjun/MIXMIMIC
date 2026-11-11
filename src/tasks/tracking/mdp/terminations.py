"""Dual-state termination terms, extracted from instantTrack ``mdp.MDP``.

Pure functions of ``(S, motion, f)`` — identical on simulator and imagined states.
``bad_pose`` is the hard boolean termination; ``soft`` is the differentiable
alive-probability complement used inside imagined rollouts.
"""

from __future__ import annotations

import torch


def _height_tilt_errors(S, motion, f):
    """Root height error ``e_z`` and tilt error ``e_tilt`` vs reference frame ``f``.

    Shared by :func:`bad_pose`, :func:`soft`, and :func:`hazard_margins` so the
    termination math and the Phase 10 termination penalty cannot drift apart (the
    dual-state contract).
    """
    p, R = S[0], S[1]
    rp, rR = motion.root_p[f], motion.root_R[f]
    e_z = (rp[..., 2] - p[..., 2]).abs()
    e_tilt = (rR[..., 2, 2] - R[..., 2, 2]).abs()
    return e_z, e_tilt


def hazard_margins(S, motion, f):
    """(e_z, e_tilt) — the root height / tilt errors to the reference (Phase 10).

    Mirrors NablaMimic ``hazard_features``; the :func:`termination_penalty` needs
    only ``e_z`` and ``e_tilt`` directly. Identical computation to :func:`bad_pose`
    / :func:`soft` (shared helper), preserving the dual-state contract.
    """
    return _height_tilt_errors(S, motion, f)


def bad_pose(S, motion, f, *, a, a_prev, xi, tcfg, **_):
    """Hard termination: root height error or tilt error exceeds thresholds.

    ``tcfg`` is a :class:`tasks.tracking.config.g1.env_cfg.TerminationsCfg` (Phase 7
    T5: thresholds moved off ``RewardCfg`` so termination and reward configs are
    separate components).
    """
    e_z, e_tilt = _height_tilt_errors(S, motion, f)
    return (e_z > tcfg.term_height) | (e_tilt > tcfg.term_tilt)


def soft(S, motion, f, *, a, a_prev, xi, tcfg, tz: float = 0.02, tt: float = 0.04, **_):
    """Differentiable termination probability (1 - alive) for imagined rollouts."""
    e_z, e_tilt = _height_tilt_errors(S, motion, f)
    alive = (1 - torch.sigmoid((e_z - tcfg.term_height) / tz)) * (1 - torch.sigmoid((e_tilt - tcfg.term_tilt) / tt))
    return 1 - alive

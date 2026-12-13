"""Tracking-task imagined-rollout reward + soft-termination (training objective).

Kept in the tracking task layer because it depends on the task-specific
``mimicenv.mdp`` reward / termination math. It is injected into the generic runner
through ``RuntimeBundle.reward_term`` so the generic runner never imports a concrete
task. Behavior is byte-identical to the former inlined version — when
``cfg.env_reward.term_penalty`` is ``None`` the penalty branch is skipped entirely
(== pre-Phase-10).
"""
from __future__ import annotations

from mimicenv.mdp import rewards as R
from mimicenv.mdp import terminations as T


def reward_term(mdp, cfg, S, f, a, a_prev):
    """Pure imagined-rollout reward + soft-termination (training objective).

    Driveable off a minimal duck-typed object (``mdp`` + ``cfg``):
    ``tests/test_term_penalty_equiv.py`` calls ``EagerRunner._reward_term`` as an
    *unbound* method on a stub carrying only those two attributes (plus the injected
    ``reward_term`` callable).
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

"""Apply per-term reward/termination overrides while keeping the dual-state contract.

.. deprecated:: Phase 7
   Prefer the typed :attr:`AlgorithmPreset.env_cfg` ``.rewards.*`` fields as the
   single source of truth. :func:`apply_term_overrides` is retained as the
   backward-compatible alias that maps the flat ``term_overrides`` dict onto the
   reward cfg on both paths; its behavior is identical to pre-Phase-7.


The tracking task labels transitions through **two** reward paths that must stay
numerically identical (``tests/test_term_duality.py``):

* the **sim path** — :class:`tasks.tracking.rl.env.TrackingSim` calls
  :func:`mimicore.mdp_eval.eval_terms` over ``terms.rewards`` and aggregates with
  ``terms.reward_weights`` (which folds ``CONTROL_DT`` into the penalty weights);
* the **imagined path** — :class:`tasks.tracking.rl.runners.eager.EagerRunner` calls
  ``self.mdp.reward(...)``, which reads **``mdp.cfg``** (the instantTrack
  ``MDP.cfg``) directly.

So an override must land on both sides or the two paths diverge. This module does
that surgically, routing each key to its target cfg (``.cfg`` for reward terms,
``.tcfg`` for termination thresholds — see :data:`TERM_CFG_MAP`):

1. rebuild ``terms.cfg`` / ``terms.tcfg`` and re-point every term param that closes
   over the rebuilt object, then recompute ``terms.reward_weights`` when reward
   fields change;
2. mirror the same field onto ``mdp.cfg`` / ``mdp.tcfg`` (non-frozen instances,
   mutated in place with ``setattr``) and refresh the cached ``mdp.soft_lo`` /
   ``mdp.soft_hi`` when ``soft_limit_factor`` changes.

Unknown override keys raise ``KeyError`` (spec G6: no silent fallback). ``track``
is intentionally **not** overridable — the imagined path hardcodes its weight to 1
with no cfg field, so allowing it would break the dual-state equality.
"""

from __future__ import annotations

import dataclasses

from tasks.tracking.config.env_cfg import TerminationsCfg
from tasks.tracking.mdp.rewards import RewardCfg, reward_weights

# User-facing override key -> (target_attr, field_name). target is "cfg" (RewardCfg,
# reward terms) or "tcfg" (TerminationsCfg, termination thresholds); both attributes
# live on TermSet (sim path) and MDP (imagined path) so one override lands on both.
# Penalty weights are exposed by their term name (action_rate / joint_limit) to match
# terms.rewards keys; the stds / thresholds use their cfg field names. Raw field
# names (e.g. w_action_rate) are also accepted 1:1 — see ALLOWED_KEYS below.
TERM_CFG_MAP: dict[str, tuple[str, str]] = {
    "body_pos_std": ("cfg", "body_pos_std"),
    "body_ori_std": ("cfg", "body_ori_std"),
    "body_linvel_std": ("cfg", "body_linvel_std"),
    "body_angvel_std": ("cfg", "body_angvel_std"),
    "root_pos_std": ("cfg", "root_pos_std"),
    "root_ori_std": ("cfg", "root_ori_std"),
    "action_rate": ("cfg", "w_action_rate"),
    "joint_limit": ("cfg", "w_joint_limit"),
    "soft_limit_factor": ("cfg", "soft_limit_factor"),
    "term_height": ("tcfg", "term_height"),
    "term_tilt": ("tcfg", "term_tilt"),
}

# Accept the aliases above *and* every raw field name on either cfg, resolved 1:1.
_FIELD_NAMES_CFG = {f.name for f in dataclasses.fields(RewardCfg)}
_FIELD_NAMES_TCFG = {f.name for f in dataclasses.fields(TerminationsCfg)}
ALLOWED_KEYS: dict[str, tuple[str, str]] = {
    **TERM_CFG_MAP,
    **{name: ("cfg", name) for name in _FIELD_NAMES_CFG},
    **{name: ("tcfg", name) for name in _FIELD_NAMES_TCFG},
}


def _resolve(overrides: dict) -> dict[tuple[str, str], object]:
    unknown = set(overrides) - set(ALLOWED_KEYS)
    if unknown:
        raise KeyError(
            f"unknown term override {sorted(unknown)!r}; allowed: {sorted(ALLOWED_KEYS)} "
            "(note: 'track' weight is hardcoded to 1 in the imagined path and cannot be overridden)"
        )
    return {ALLOWED_KEYS[k]: v for k, v in overrides.items()}


def apply_term_overrides(terms, mdp, overrides: dict) -> None:
    """Mutate ``terms`` and ``mdp`` in place so both reward paths honor ``overrides``.

    ``overrides`` maps a user-facing key (see :data:`ALLOWED_KEYS`) to a scalar.
    Empty dict is a no-op. Raises ``KeyError`` on unknown keys. Reward fields target
    ``.cfg`` (RewardCfg); termination thresholds target ``.tcfg`` (TerminationsCfg) —
    each is rebuilt/re-pointed on the sim path and mirrored in place on the imagined
    path, preserving the dual-state contract.
    """
    if not overrides:
        return
    resolved = _resolve(overrides)  # {(target, field): value}
    cfg_updates = {field: val for (target, field), val in resolved.items() if target == "cfg"}
    tcfg_updates = {field: val for (target, field), val in resolved.items() if target == "tcfg"}

    # ---- sim path: rebuild cfgs + re-point every term param that closes over them ----
    if cfg_updates:
        new_cfg = dataclasses.replace(terms.cfg, **cfg_updates)
        terms.cfg = new_cfg
        for term in terms.rewards.values():
            params = getattr(term, "params", None)
            if isinstance(params, dict) and "cfg" in params:
                params["cfg"] = new_cfg
        # cosmetic consistency: aggregate_reward uses reward_weights (not .weight), but
        # keep the per-term .weight from lying about the folded penalty.
        if "action_rate" in terms.rewards:
            terms.rewards["action_rate"].weight = new_cfg.w_action_rate
        if "joint_limit" in terms.rewards:
            terms.rewards["joint_limit"].weight = new_cfg.w_joint_limit
        terms.reward_weights = reward_weights(new_cfg)
    if tcfg_updates:
        new_tcfg = dataclasses.replace(terms.tcfg, **tcfg_updates)
        terms.tcfg = new_tcfg
        for term in terms.terminations.values():
            params = getattr(term, "params", None)
            if isinstance(params, dict) and "tcfg" in params:
                params["tcfg"] = new_tcfg

    # ---- imagined path: mirror onto the non-frozen MDP.cfg / MDP.tcfg in place ----
    for field, val in cfg_updates.items():
        setattr(mdp.cfg, field, val)
    for field, val in tcfg_updates.items():
        setattr(mdp.tcfg, field, val)
    # soft_lo / soft_hi are cached at MDP construction and read by mdp.reward
    # instead of re-reading cfg.soft_limit_factor, so refresh them when it moves.
    if "soft_limit_factor" in cfg_updates:
        kin = mdp.kin
        mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
        factor = mdp.cfg.soft_limit_factor  # mutated above
        mdp.soft_lo = mid - half * factor
        mdp.soft_hi = mid + half * factor

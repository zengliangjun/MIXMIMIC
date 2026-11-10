"""Dual-state term heads for the tracking task (reward / termination / observation / events).

These are pure-state functions dispatched by :func:`mimicore.mdp_eval.eval_terms`;
see ``docs/02_module_spec.md`` §4 for the contract.
"""

from . import events, observations, rewards, terminations
from .mdp import MDP, RewardCfg
from .rewards import CONTACT_Z, MAX_STEP_REWARD, reward_weights

__all__ = [
    "events", "observations", "rewards", "terminations",
    "MDP", "RewardCfg", "reward_weights", "CONTACT_Z", "MAX_STEP_REWARD",
]

"""T2: build_g1_runtime consumes env_cfg.rewards as the single reward source.

Guards AC-3: the default env_cfg makes ``mdp.cfg`` (imagined path) and
``terms.cfg`` (sim path) equal the current hardcoded ``RewardCfg()`` byte-for-byte,
and a non-default ``env_cfg.rewards`` reaches BOTH paths (the wiring isn't
default-only). Bit-exactness of the full numerics is guarded separately by
``test_scalar_alignment`` / ``test_term_duality``.
"""
from __future__ import annotations

import dataclasses

import pytest
import torch

from tasks.tracking.config.g1 import build_g1_runtime
from tasks.tracking.config.g1.env_cfg import TrackingEnvCfg, make_default_env_cfg
from tasks.tracking.mdp.rewards import RewardCfg

dev = "cuda" if torch.cuda.is_available() else "cpu"


def _field_dict(cfg):
    return {f.name: getattr(cfg, f.name) for f in dataclasses.fields(cfg)}


# --- TR-2.1: default env_cfg → mdp.cfg / terms.cfg == default RewardCfg ---
def test_env_cfg_none_gives_default_reward_cfgs_on_both_paths():
    _, _, _, _, mdp, _, terms = build_g1_runtime(dev)
    expected = RewardCfg()
    assert _field_dict(mdp.cfg) == _field_dict(expected)
    assert _field_dict(terms.cfg) == _field_dict(expected)


def test_explicit_default_env_cfg_equals_none():
    _, _, _, _, mdp_none, _, terms_none = build_g1_runtime(dev)
    _, _, _, _, mdp_def, _, terms_def = build_g1_runtime(dev, env_cfg=make_default_env_cfg())
    expected = RewardCfg()
    assert _field_dict(mdp_def.cfg) == _field_dict(expected)
    assert _field_dict(terms_def.cfg) == _field_dict(expected)
    # explicit default == None path, field-by-field on both cfgs
    assert _field_dict(mdp_def.cfg) == _field_dict(mdp_none.cfg)
    assert _field_dict(terms_def.cfg) == _field_dict(terms_none.cfg)


def test_non_default_rewards_reach_both_paths():
    """env_cfg.rewards.* is the single source: it must land on mdp.cfg AND terms.cfg."""
    env_cfg = TrackingEnvCfg(rewards=RewardCfg(w_action_rate=-0.5, body_pos_std=0.4))
    _, _, _, _, mdp, _, terms = build_g1_runtime(dev, env_cfg=env_cfg)
    assert mdp.cfg.w_action_rate == -0.5
    assert mdp.cfg.body_pos_std == 0.4
    assert terms.cfg.w_action_rate == -0.5
    assert terms.cfg.body_pos_std == 0.4
    # the sim path's aggregate weights reflect the overridden penalty weight
    from mimicore.motion import CONTROL_DT
    assert terms.reward_weights["action_rate"] == pytest.approx(-0.5 * CONTROL_DT)
    # reward terms close over terms.cfg; termination terms close over terms.tcfg
    assert terms.rewards["track"].params["cfg"] is terms.cfg
    assert terms.terminations["bad_pose"].params["tcfg"] is terms.tcfg

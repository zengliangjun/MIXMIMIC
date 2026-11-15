"""T1: component env cfg default equivalence + serialization round-trip.

Guards AC-1 (defaults == current hardcoded behavior) and AC-2 (json-safe
serialize/deserialize with tuple/list + nested dataclass + forward-compat).
"""
from __future__ import annotations

import dataclasses

import pytest

from mimicore.sensing import ImuCfg, JointVelFilterCfg, SensingCfg
from tasks.tracking.config.env_cfg import (
    ActionCfg,
    CommandsCfg,
    EventsCfg,
    ObservationsCfg,
    SceneCfg,
    TerminationsCfg,
    TrackingEnvCfg,
    env_cfg_from_dict,
    env_cfg_to_dict,
    make_default_env_cfg,
)
from tasks.tracking.config.motion_cfg import MotionCfg
from tasks.tracking.config.g1.spec import g1_spec
from tasks.tracking.config.robots.g1.assets.g1_spec import SPEC
from tasks.tracking.mdp.rewards import RewardCfg


# --- TR-1.1: every component default equals the current hardcoded value ---
def test_default_env_cfg_rewards_matches_RewardCfg():
    assert make_default_env_cfg().rewards == RewardCfg()


def test_default_terminations_hold_thresholds():
    t = make_default_env_cfg().terminations
    assert t.term_height == 0.25
    assert t.term_tilt == 0.8
    # T5: thresholds extracted off RewardCfg — it must no longer carry them
    reward_field_names = {f.name for f in dataclasses.fields(RewardCfg)}
    assert "term_height" not in reward_field_names
    assert "term_tilt" not in reward_field_names


def test_default_observations_match_current():
    o = make_default_env_cfg().observations
    assert o.hist == 10
    assert o.noise == SensingCfg()


def test_default_events_match_env_py_literals():
    e = make_default_env_cfg().events
    assert e.bin_ema_g == 0.8
    assert e.bin_ema_fail == 0.9


def test_default_commands_match_current():
    c = make_default_env_cfg().commands
    assert c.motion == MotionCfg()
    assert c.goal_frames == 10
    # Phase 8: wm_window moved out of CommandsCfg into the per-algo WMCfg; it is
    # no longer a field here (guarded by test_algo_registry_base).
    assert "wm_window" not in {f.name for f in dataclasses.fields(CommandsCfg)}


def test_default_action_matches_g1_spec():
    a = make_default_env_cfg(spec=g1_spec()).action
    assert a.action_scale == SPEC.action_scale
    assert a.default_joint_pos == SPEC.default_joint_pos


def test_default_scene_matches_make_scene_cfg_literals():
    s = make_default_env_cfg().scene
    assert s.num_envs == 4096
    assert s.env_spacing == 0.0
    assert s.terrain_type == "plane"


def test_default_env_cfg_equals_all_component_defaults():
    # make_default_env_cfg() must equal the bare-default composition (minus ActionCfg,
    # which the bare constructor leaves empty — only make_default populates it).
    cfg = make_default_env_cfg()
    assert cfg.rewards == RewardCfg()
    assert cfg.terminations == TerminationsCfg()
    assert cfg.observations == ObservationsCfg()
    assert cfg.events == EventsCfg()
    assert cfg.commands == CommandsCfg()
    assert cfg.scene == SceneCfg()


# --- TR-1.2: unknown fields fail loud (TypeError) ---
def test_unknown_component_field_raises():
    with pytest.raises(TypeError):
        TerminationsCfg(term_height=0.3, bogus_field=1)
    with pytest.raises(TypeError):
        ObservationsCfg(hist=5, does_not_exist=1)


def test_unknown_env_field_raises():
    with pytest.raises(TypeError):
        TrackingEnvCfg(rewards=RewardCfg(), not_a_component=1)


# --- TR-1.3: round-trip equality incl. tuple + nested dataclass; forward-compat ---
def _non_default_cfg() -> TrackingEnvCfg:
    return TrackingEnvCfg(
        rewards=RewardCfg(w_action_rate=-0.5, body_pos_std=0.4),
        terminations=TerminationsCfg(term_height=0.3, term_tilt=0.7),
        observations=ObservationsCfg(
            hist=7,
            noise=SensingCfg(
                delay_hold_prob=0.5,
                noise_joint_pos=0.02,
                imu=ImuCfg(tilt=0.1, gyro_bias=0.05),
                joint_vel_filter=JointVelFilterCfg(
                    tau={"left_knee_joint": 0.1},
                    tau_scale_range=(0.5, 2.0),
                    raw_noise_std=0.01,
                ),
            ),
        ),
        events=EventsCfg(bin_ema_g=0.7),
        commands=CommandsCfg(goal_frames=6),
        scene=SceneCfg(num_envs=1024, terrain_type="plane"),
    )


def test_round_trip_preserves_equality():
    cfg = _non_default_cfg()
    d = env_cfg_to_dict(cfg)
    # tuples must have become lists (json-safe)
    assert isinstance(d["observations"]["noise"]["joint_vel_filter"]["tau_scale_range"], list)
    restored = env_cfg_from_dict(d)
    assert restored == cfg
    # tuple field restored to tuple
    assert isinstance(restored.observations.noise.joint_vel_filter.tau_scale_range, tuple)


def test_from_dict_missing_field_falls_back_to_default():
    d = env_cfg_to_dict(_non_default_cfg())
    del d["terminations"]  # missing component -> default
    restored = env_cfg_from_dict(d)
    assert restored.terminations == TerminationsCfg()
    # unaffected components keep their values
    assert restored.rewards.w_action_rate == -0.5


def test_from_dict_unknown_keys_ignored():
    d = env_cfg_to_dict(_non_default_cfg())
    d["audit_meta"] = "ignored"
    d["observations"]["noise"]["unknown_nested"] = 1
    # must not raise
    restored = env_cfg_from_dict(d)
    assert restored == _non_default_cfg()


def test_from_dict_none_returns_default():
    assert env_cfg_from_dict(None) == make_default_env_cfg()


def test_bare_defaults_round_trip():
    cfg = make_default_env_cfg()
    assert env_cfg_from_dict(env_cfg_to_dict(cfg)) == cfg


def test_every_component_is_a_dataclass():
    for cls in (TerminationsCfg, ObservationsCfg, EventsCfg, CommandsCfg, ActionCfg, SceneCfg, TrackingEnvCfg):
        assert dataclasses.is_dataclass(cls)

"""T3: AlgorithmPreset.env_cfg field + checkpoint/args round-trip + backward compat.

Guards AC-4: a non-default env_cfg round-trips through cfg_to_dict/cfg_from_dict
(including nested dataclasses + a JSON encode/decode, since it lands in args.json);
old dicts without an env_cfg key (or with explicit null) load as None so the runtime
falls back to the default; test_compat stays green.
"""
from __future__ import annotations

import dataclasses
import json

from mimic.config import AlgorithmPreset, cfg_from_dict, cfg_to_dict, validate
from mimicore.sensing import ImuCfg, JointVelFilterCfg, SensingCfg
from tasks.tracking.config.g1.env_cfg import (
    ObservationsCfg,
    TrackingEnvCfg,
    make_default_env_cfg,
)
from tasks.tracking.mdp.rewards import RewardCfg


def _rich_env_cfg() -> TrackingEnvCfg:
    return TrackingEnvCfg(
        rewards=RewardCfg(w_action_rate=-0.5, body_pos_std=0.4),
        observations=ObservationsCfg(
            hist=7,
            noise=SensingCfg(
                delay_hold_prob=0.5,
                imu=ImuCfg(tilt=0.1, gyro_bias=0.05),
                joint_vel_filter=JointVelFilterCfg(
                    tau={"left_knee_joint": 0.1},
                    tau_scale_range=(0.5, 2.0),
                ),
            ),
        ),
    )


# --- TR-3.1: env_cfg round-trips through the preset dict (no fields lost) ---
def test_env_cfg_round_trips_through_preset_dict():
    env = _rich_env_cfg()
    cfg = AlgorithmPreset(env_cfg=env)
    d = cfg_to_dict(cfg)
    assert isinstance(d["env_cfg"], dict)
    assert d["env_cfg"]["rewards"]["w_action_rate"] == -0.5
    # nested + tuple survived json-safe serialization
    assert isinstance(d["env_cfg"]["observations"]["noise"]["joint_vel_filter"]["tau_scale_range"], list)
    restored = cfg_from_dict(d)
    assert restored.env_cfg is not None
    assert restored.env_cfg == env
    # tuple field is back to a tuple
    assert isinstance(restored.env_cfg.observations.noise.joint_vel_filter.tau_scale_range, tuple)
    # other preset fields untouched
    assert restored.lr == cfg.lr
    assert restored.term_overrides == {}


def test_env_cfg_survives_json_encode_decode():
    """args.json is written via json.dump(cfg_to_dict(cfg)) — the env_cfg must round-trip."""
    cfg = AlgorithmPreset(env_cfg=_rich_env_cfg())
    raw = json.loads(json.dumps(cfg_to_dict(cfg)))  # what a checkpoint stores
    restored = cfg_from_dict(raw)
    assert restored.env_cfg == cfg.env_cfg


def test_default_preset_env_cfg_is_none_and_serializes_as_null():
    cfg = AlgorithmPreset()
    assert cfg.env_cfg is None
    d = cfg_to_dict(cfg)
    assert d["env_cfg"] is None
    assert cfg_from_dict(d).env_cfg is None


# --- TR-3.2: old ckpt / flat args without env_cfg -> None -> runtime default ---
def test_old_dict_without_env_cfg_key_loads_as_none():
    d = cfg_to_dict(AlgorithmPreset(lr=1e-4))
    del d["env_cfg"]  # simulate a pre-Phase-7 checkpoint
    restored = cfg_from_dict(d)
    assert restored.env_cfg is None
    assert restored.lr == 1e-4  # unaffected fields preserved


def test_minimal_dict_loads_with_env_cfg_none():
    restored = cfg_from_dict({"lr": 1e-4, "iterations": 10})
    assert restored.env_cfg is None
    assert restored.iterations == 10


def test_explicit_null_env_cfg_loads_as_none():
    restored = cfg_from_dict({"env_cfg": None})
    assert restored.env_cfg is None


def test_env_cfg_unknown_nested_keys_are_ignored():
    # forward-compat: a future checkpoint with extra env_cfg metadata must load
    env = make_default_env_cfg()
    d = cfg_to_dict(AlgorithmPreset(env_cfg=env))
    d["env_cfg"]["audit_meta"] = "ignored"
    d["env_cfg"]["rewards"]["future_field"] = 1
    restored = cfg_from_dict(d)
    assert restored.env_cfg is not None
    assert restored.env_cfg == env


def test_with_overrides_accepts_env_cfg():
    cfg = AlgorithmPreset().with_overrides(env_cfg=make_default_env_cfg())
    assert cfg.env_cfg is not None


# --- Phase 8 (T7): wm_window migrated out of env_cfg.commands into WMCfg ---
def test_projected_preset_serializes_wm_window_top_level_not_in_commands():
    # wm_window now lives in the per-algo WMCfg and is projected to the flat
    # field; it must NOT leak back into env_cfg.commands (no dual source in the
    # serialized args a checkpoint stores).
    from tasks.tracking.config.g1 import get_preset

    d = cfg_to_dict(get_preset("supermimic"))
    assert d["wm_window"] == 8                       # single source: flat field
    assert "wm_window" not in d["env_cfg"]["commands"]


def test_old_ckpt_with_commands_wm_window_loads_ignoring_dead_key():
    # Simulate a pre-Phase-8 checkpoint: flat wm_window + the stale
    # env_cfg.commands.wm_window (the old latent dual-source). After the field
    # moved out, the loader must ignore the dead key without crashing, and the
    # flat field (now authoritative) is preserved + the result validates.
    d = cfg_to_dict(AlgorithmPreset(wm_window=8, env_cfg=make_default_env_cfg()))
    d["env_cfg"]["commands"]["wm_window"] = 16       # stale pre-Phase-8 key
    restored = cfg_from_dict(d)                       # must not raise
    assert restored.wm_window == 8                    # flat field authoritative
    assert "wm_window" not in {
        f.name for f in dataclasses.fields(restored.env_cfg.commands)
    }
    validate(restored)                                # loaded config is runnable

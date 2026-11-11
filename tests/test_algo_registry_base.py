"""Phase 8 T1: 5-config base classes + default equivalence + wm_window migration.

Guards AC-1:
* TR-1.1: the frozen pre-Phase-8 baseline fixture exists and is well-formed.
* TR-1.2: every base-config field default == the corresponding AlgorithmPreset
  default (the 5 configs are the single authoritative source; defaults must be
  byte-identical to today's flat defaults).
* TR-1.3: wm_window left CommandsCfg (moved to WMCfg); WMCfg default is 8;
  constructing any base with an unknown field raises TypeError (fail-loud).
"""
from __future__ import annotations

import dataclasses
import json
import os

import pytest

from mimic.config import AlgorithmPreset
from tasks.tracking.config.g1.env_cfg import CommandsCfg
from tasks.tracking.config.robots.g1.base import BaseEnvRLCfg, BaseWMRLCfg, BaseWMCfg
from tasks.tracking.config.robots.g1.g1_cfg import G1RobotCfg

FIXTURE = os.path.join(
    os.path.dirname(__file__), "fixtures", "algo_registry_baseline.json"
)


# --- TR-1.1: frozen baseline fixture exists & well-formed ---
def test_baseline_fixture_exists_and_well_formed():
    assert os.path.isfile(FIXTURE), "run /tmp/capture_baseline.py first (read-only)"
    with open(FIXTURE) as f:
        snap = json.load(f)
    assert set(snap) == {
        "supermimic",
        "instanttrack",
        "blinkmimic",
        "nablamimic",
        "shac",
    }
    for name, d in snap.items():
        assert "env_cfg" in d  # effective runtime env config is captured
        flat = {k: v for k, v in d.items() if k != "env_cfg"}
        # 97 flat algorithm fields (env_cfg is the 98th). Frozen baseline moved
        # 87 -> 92 in Phase 10 Batch 1 (+5: critic_pre_state, term_penalty,
        # reset_sampling, uniform_over, actor_ema_warmup) and 92 -> 97 in Batch 2
        # (+5: anchor_to_decoder, enc_hoist, at_kwin, at_lr, at_delta_floor).
        assert len(flat) == 97, f"{name}: expected 97 flat fields, got {len(flat)}"


# --- TR-1.2: every base field default == AlgorithmPreset default ---
@pytest.mark.parametrize(
    "base_cls", [BaseWMCfg, BaseEnvRLCfg, BaseWMRLCfg, G1RobotCfg]
)
def test_base_defaults_equal_algorithm_preset_defaults(base_cls):
    base = base_cls()
    preset = AlgorithmPreset()
    for f in dataclasses.fields(base_cls):
        if f.name == "robot":
            # G1RobotCfg.robot mirrors the registry metadata / AlgorithmPreset.robot
            assert getattr(base, f.name) == getattr(preset, "robot")
            continue
        assert f.name in {x.name for x in dataclasses.fields(AlgorithmPreset)}, (
            f"{base_cls.__name__}.{f.name} not an AlgorithmPreset field — "
            "update the field-ownership table"
        )
        assert getattr(base, f.name) == getattr(preset, f.name), (
            f"{base_cls.__name__}.{f.name} default {getattr(base, f.name)!r} != "
            f"AlgorithmPreset.{f.name} default {getattr(preset, f.name)!r}"
        )


# --- TR-1.3: wm_window migrated; fail-loud on unknown fields ---
def test_commands_cfg_no_longer_has_wm_window():
    field_names = {f.name for f in dataclasses.fields(CommandsCfg)}
    assert "wm_window" not in field_names


def test_wm_cfg_default_wm_window_is_8():
    assert BaseWMCfg().wm_window == 8


@pytest.mark.parametrize(
    "base_cls,kwargs",
    [
        (BaseWMCfg, {"wm_window": 8, "bogus": 1}),
        (BaseEnvRLCfg, {"backend": "eager", "nope": 1}),
        (BaseWMRLCfg, {"lr": 1e-4, "unknown": 1}),
        (G1RobotCfg, {"robot": "g1", "extra": 1}),
    ],
)
def test_base_unknown_field_raises_typeerror(base_cls, kwargs):
    with pytest.raises(TypeError):
        base_cls(**kwargs)

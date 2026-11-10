"""Phase 8/9 T2: per-algorithm subdirectories + self-written registry.

Guards AC-2 / AC-3:
* TR-2.1: ``list_algos()`` is sorted; each of the 5 algo subdirs contains the
  4 config files + ``__init__.py``.
* TR-2.2: ``load_algo_configs`` returns 5 correctly-typed config objects for
  the 5 registered algos; unknown names raise ``KeyError``; a bad entry-point
  (missing module / missing attr / no colon) raises with the algo name and
  entry-point in the message (fail-loud, no silent fallback).
* TR-2.3: every owned field (wm / wmrl / envrl) of the 5 algos equals the
  frozen pre-migration snapshot value; the src tree imports gymnasium zero
  times (no new dependency, Phase 7 rule).

Note: ``assemble_algo`` (which projects the bundle into an ``AlgorithmPreset``)
lands in T3; T2 exercises the registry at the config-object layer via
``load_algo_configs`` / ``list_algos``.
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import pytest

from tasks.tracking.config.g1.env_cfg import TrackingEnvCfg
from tasks.tracking.config.robots.g1 import registry
from tasks.tracking.config.robots.g1.base import BaseEnvRLCfg, BaseWMRLCfg, BaseWMCfg
from tasks.tracking.config.robots.g1.blinkmimic.envrl_cfg import BlinkMimicEnvRLCfg
from tasks.tracking.config.robots.g1.blinkmimic.wm_cfg import BlinkMimicWMCfg
from tasks.tracking.config.robots.g1.blinkmimic.wmrl_cfg import BlinkMimicWMRLCfg
from tasks.tracking.config.robots.g1.g1_cfg import G1RobotCfg
from tasks.tracking.config.robots.g1.instanttrack.envrl_cfg import (
    InstantTrackEnvRLCfg,
)
from tasks.tracking.config.robots.g1.instanttrack.wm_cfg import InstantTrackWMCfg
from tasks.tracking.config.robots.g1.instanttrack.wmrl_cfg import InstantTrackWMRLCfg
from tasks.tracking.config.robots.g1.nablamimic.envrl_cfg import NablaMimicEnvRLCfg
from tasks.tracking.config.robots.g1.nablamimic.wm_cfg import NablaMimicWMCfg
from tasks.tracking.config.robots.g1.nablamimic.wmrl_cfg import NablaMimicWMRLCfg
from tasks.tracking.config.robots.g1.shac.envrl_cfg import ShacEnvRLCfg
from tasks.tracking.config.robots.g1.shac.wm_cfg import ShacWMCfg
from tasks.tracking.config.robots.g1.shac.wmrl_cfg import ShacWMRLCfg
from tasks.tracking.config.robots.g1.supermimic.envrl_cfg import SuperMimicEnvRLCfg
from tasks.tracking.config.robots.g1.supermimic.wm_cfg import SuperMimicWMCfg
from tasks.tracking.config.robots.g1.supermimic.wmrl_cfg import SuperMimicWMRLCfg

FIXTURE = os.path.join(
    os.path.dirname(__file__), "fixtures", "algo_registry_baseline.json"
)
SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
G1_DIR = SRC_ROOT / "tasks" / "tracking" / "config" / "robots" / "g1"

# The canonical sorted set of all migrated algorithms (Phase 9: 5 algos).
ALL_ALGOS = ["blinkmimic", "instanttrack", "nablamimic", "shac", "supermimic"]

# Valid entry-points reused when injecting a single bad slot for fail-loud tests.
_VALID = dict(
    g1_cfg="tasks.tracking.config.robots.g1.g1_cfg:G1RobotCfg",
    wm_cfg="tasks.tracking.config.robots.g1.supermimic.wm_cfg:SuperMimicWMCfg",
    envrl_cfg="tasks.tracking.config.robots.g1.supermimic.envrl_cfg:SuperMimicEnvRLCfg",
    wmrl_cfg="tasks.tracking.config.robots.g1.supermimic.wmrl_cfg:SuperMimicWMRLCfg",
)


def _load_snapshot() -> dict:
    with open(FIXTURE) as f:
        return json.load(f)


# --- TR-2.1: list_algos sorted + subdir layout ---
def test_list_algos_is_sorted():
    assert registry.list_algos() == ALL_ALGOS


def test_each_algo_subdir_has_five_config_files():
    expected = {"env_cfg.py", "wm_cfg.py", "envrl_cfg.py", "wmrl_cfg.py", "__init__.py"}
    for algo in ALL_ALGOS:
        d = G1_DIR / algo
        assert d.is_dir(), f"missing algo subdir: {d}"
        assert {p.name for p in d.glob("*.py")} == expected, (
            f"{algo}: expected {expected}, got {sorted(p.name for p in d.glob('*.py'))}"
        )


# --- TR-2.2: load returns correct types; fail-loud on bad input ---
@pytest.mark.parametrize(
    "name,wm_t,envrl_t,wmrl_t,gradient",
    [
        ("supermimic", SuperMimicWMCfg, SuperMimicEnvRLCfg, SuperMimicWMRLCfg, "direct_bptt"),
        ("instanttrack", InstantTrackWMCfg, InstantTrackEnvRLCfg, InstantTrackWMRLCfg, "direct_bptt"),
        ("blinkmimic", BlinkMimicWMCfg, BlinkMimicEnvRLCfg, BlinkMimicWMRLCfg, "direct_bptt"),
        ("nablamimic", NablaMimicWMCfg, NablaMimicEnvRLCfg, NablaMimicWMRLCfg, "perrow_clip_target"),
        ("shac", ShacWMCfg, ShacEnvRLCfg, ShacWMRLCfg, "direct_bptt"),
    ],
)
def test_load_algo_configs_returns_correct_types(name, wm_t, envrl_t, wmrl_t, gradient):
    b = registry.load_algo_configs(name)
    assert b.name == name
    assert isinstance(b.g1, G1RobotCfg)
    assert isinstance(b.env, TrackingEnvCfg)
    assert isinstance(b.wm, wm_t)
    assert isinstance(b.envrl, envrl_t)
    assert isinstance(b.wmrl, wmrl_t)
    # identity metadata: all 5 share tracking/g1/learned_wm; gradient differs for
    # nablamimic (perrow_clip_target action-target recipe) vs. the rest (direct_bptt)
    assert (b.task, b.robot, b.dynamics) == ("tracking", "g1", "learned_wm")
    assert b.gradient == gradient


def test_load_unknown_algo_raises_keyerror():
    with pytest.raises(KeyError) as ei:
        registry.load_algo_configs("definitely_not_an_algo")
    assert "definitely_not_an_algo" in str(ei.value)


def test_bad_entrypoint_missing_module_raises_with_context():
    registry.register_algo(
        "_bad_mod", env_cfg="no.such.module_xyz:Attr", **_VALID
    )
    try:
        with pytest.raises(ImportError) as ei:
            registry.load_algo_configs("_bad_mod")
        msg = str(ei.value)
        assert "_bad_mod" in msg
        assert "no.such.module_xyz" in msg
    finally:
        registry._REGISTRY.pop("_bad_mod", None)


def test_bad_entrypoint_missing_attr_raises_with_context():
    registry.register_algo(
        "_bad_attr",
        env_cfg="tasks.tracking.config.robots.g1.g1_cfg:NoSuchAttr",
        **_VALID,
    )
    try:
        with pytest.raises(ImportError) as ei:
            registry.load_algo_configs("_bad_attr")
        msg = str(ei.value)
        assert "_bad_attr" in msg
        assert "NoSuchAttr" in msg
    finally:
        registry._REGISTRY.pop("_bad_attr", None)


def test_malformed_entrypoint_no_colon_raises_valueerror():
    registry.register_algo(
        "_bad_fmt", env_cfg="tasks.tracking.config.robots.g1.g1_cfg", **_VALID
    )
    try:
        with pytest.raises(ValueError) as ei:
            registry.load_algo_configs("_bad_fmt")
        msg = str(ei.value)
        assert "_bad_fmt" in msg
        assert "module:Attr" in msg
    finally:
        registry._REGISTRY.pop("_bad_fmt", None)


def test_list_algos_unpolluted_after_fail_loud_probes():
    # the temp registrations above are cleaned up in finally; list stays canonical
    assert registry.list_algos() == ALL_ALGOS


# --- TR-2.3: owned fields == frozen snapshot; no gymnasium dependency ---
@pytest.mark.parametrize("name", ALL_ALGOS)
def test_owned_fields_match_frozen_snapshot(name):
    bundle = registry.load_algo_configs(name)
    snap = _load_snapshot()[name]
    components = {"wm": bundle.wm, "wmrl": bundle.wmrl, "envrl": bundle.envrl}
    for slot, cfg in components.items():
        for f in dataclasses.fields(cfg):
            assert f.name in snap, f"{name}.{slot}.{f.name} not in snapshot"
            actual = getattr(cfg, f.name)
            expected = snap[f.name]
            if isinstance(actual, tuple) and isinstance(expected, list):
                expected = tuple(expected)  # JSON serializes tuples as lists
            assert actual == expected, (
                f"{name}.{slot}.{f.name}: {actual!r} != snapshot {expected!r}"
            )


def _field_vals(obj) -> dict:
    return {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj)}


def test_supermimic_owned_fields_equal_base_defaults():
    # supermimic is the bit-exact baseline: every owned field value == base
    # default (compare values, not types — dataclass __eq__ is type-strict).
    bundle = registry.load_algo_configs("supermimic")
    assert _field_vals(bundle.wm) == _field_vals(BaseWMCfg())
    assert _field_vals(bundle.envrl) == _field_vals(BaseEnvRLCfg())
    assert _field_vals(bundle.wmrl) == _field_vals(BaseWMRLCfg())


def test_src_tree_has_no_gymnasium_import():
    offenders = []
    for py in SRC_ROOT.rglob("*.py"):
        for i, line in enumerate(py.read_text().splitlines(), 1):
            s = line.strip()
            if s.startswith("import gymnasium") or s.startswith("from gymnasium"):
                offenders.append(f"{py.relative_to(SRC_ROOT)}:{i}: {line.strip()}")
    assert not offenders, "gymnasium imports found in src:\n" + "\n".join(offenders)

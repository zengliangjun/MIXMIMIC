"""Per-algorithm registry: each algorithm is a direct ``AlgorithmPreset``.

Guards:
* ``list_algos()`` is sorted and lists the 5 migrated algos; each algo subdir
  contains a ``preset.py`` (the ``make_preset`` factory) + ``__init__.py``.
* ``assemble_algo(name)`` returns a fresh ``AlgorithmPreset`` carrying the
  correct selection identity and a populated default ``env_cfg`` for every
  algo; unknown names raise ``KeyError``.
* Dual-source convergence (env_cfg authoritative): ``num_envs`` /
  ``goal_frames`` / ``hist`` track the env object for every algo.
* IO / runtime fields and the deprecated ``term_overrides`` alias keep the
  ``AlgorithmPreset()`` defaults (untouched by assembly).
* ``get_preset`` / ``list_presets`` mirror the registry; supermimic's flat
  fields equal the ``AlgorithmPreset`` component defaults (it is the baseline).
* The frozen baseline fixture is well-formed; the src tree imports gymnasium
  zero times (Phase 7 rule: no new dependency).

Field-value fidelity against the frozen snapshot is guarded separately by
``test_algo_registry_bitexact.py`` (unchanged).
"""
from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import pytest

from mimic.config import AlgorithmPreset, cfg_to_dict
from tasks.tracking.config.g1 import get_preset, list_presets
from tasks.tracking.config.env_cfg import (
    CommandsCfg,
    TrackingEnvCfg,
    make_default_env_cfg,
)
from tasks.tracking.config.g1.spec import g1_spec
from tasks.tracking.config.robots import registry

FIXTURE = os.path.join(
    os.path.dirname(__file__), "fixtures", "algo_registry_baseline.json"
)
SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
G1_DIR = SRC_ROOT / "tasks" / "tracking" / "config" / "robots" / "g1"

# The canonical sorted set of all migrated algorithms.
ALL_ALGOS = ["blinkmimic", "instanttrack", "nablamimic", "shac", "supermimic"]


def _load_snapshot() -> dict:
    with open(FIXTURE) as f:
        return json.load(f)


# --- listing + subdir layout ---
def test_list_algos_is_sorted():
    assert registry.list_algos() == ALL_ALGOS


def test_list_presets_matches_registry():
    assert list_presets() == ALL_ALGOS


def test_each_algo_subdir_has_preset_and_init():
    expected = {"preset.py", "__init__.py"}
    for algo in ALL_ALGOS:
        d = G1_DIR / algo
        assert d.is_dir(), f"missing algo subdir: {d}"
        assert {p.name for p in d.glob("*.py")} == expected, (
            f"{algo}: expected {expected}, got "
            f"{sorted(p.name for p in d.glob('*.py'))}"
        )


# --- frozen baseline fixture well-formed ---
def test_baseline_fixture_exists_and_well_formed():
    assert os.path.isfile(FIXTURE), "frozen baseline fixture missing"
    snap = _load_snapshot()
    assert set(snap) == set(ALL_ALGOS)
    for name, d in snap.items():
        assert "env_cfg" in d
        flat = {k: v for k, v in d.items() if k != "env_cfg"}
        assert len(flat) == 97, (
            f"{name}: expected 97 flat fields, got {len(flat)}"
        )


# --- assemble: type + identity + env_cfg ---
@pytest.mark.parametrize(
    "name,gradient",
    [
        ("supermimic", "direct_bptt"),
        ("instanttrack", "direct_bptt"),
        ("blinkmimic", "direct_bptt"),
        ("nablamimic", "perrow_clip_target"),
        ("shac", "direct_bptt"),
    ],
)
def test_assemble_returns_preset_with_identity(name, gradient):
    p = registry.assemble_algo(name)
    assert isinstance(p, AlgorithmPreset)
    assert (p.task, p.robot, p.dynamics) == ("tracking", "g1", "learned_wm")
    assert p.gradient == gradient
    assert isinstance(p.env_cfg, TrackingEnvCfg)
    assert p.env_cfg == make_default_env_cfg(spec=g1_spec())


# --- fresh instance + mutation isolation ---
def test_assemble_returns_fresh_isolated_instances():
    a = registry.assemble_algo("supermimic")
    b = registry.assemble_algo("supermimic")
    assert a is not b
    a2 = a.with_overrides(lr=1e-3)
    assert a2.optimizer.lr == 1e-3
    assert b.optimizer.lr == 2e-4  # untouched


# --- dual-source convergence (env_cfg authoritative) ---
@pytest.mark.parametrize("name", ALL_ALGOS)
def test_assemble_dual_source_fields_match_env(name):
    env = make_default_env_cfg()
    p = registry.assemble_algo(name)
    assert p.num_envs == env.scene.num_envs
    assert p.goal_frames == env.commands.goal_frames
    assert p.hist == env.observations.hist
    # wm_window / lr are always present (component-owned) and internally consistent
    assert p.wm_window == p.rollout.wm_window
    assert p.lr == p.optimizer.lr


# --- IO / runtime + deprecated fields stay at preset defaults ---
def test_io_and_deprecated_fields_stay_at_preset_defaults():
    base = AlgorithmPreset()
    preset = registry.assemble_algo("supermimic")
    untouched = (
        "play",
        "log_every",
        "seed",
        "max_hours",
        "motion_dir",
        "log_dir",
        "run_dir",
        "ckpt",
        "resume",
    )
    for f in untouched:
        assert getattr(preset, f) == getattr(base, f), (
            f"{f} should keep the AlgorithmPreset() default, got "
            f"{getattr(preset, f)!r}"
        )
    assert preset.term_overrides == {}


# --- supermimic is the bit-exact baseline: flat fields == component defaults ---
def test_supermimic_flat_fields_equal_preset_defaults():
    base = cfg_to_dict(AlgorithmPreset())
    sup = cfg_to_dict(registry.assemble_algo("supermimic"))
    base_flat = {k: v for k, v in base.items() if k != "env_cfg"}
    sup_flat = {k: v for k, v in sup.items() if k != "env_cfg"}
    assert sup_flat == base_flat


# --- get_preset parity ---
@pytest.mark.parametrize("name", ALL_ALGOS)
def test_get_preset_matches_assemble_algo(name):
    assert cfg_to_dict(get_preset(name)) == cfg_to_dict(registry.assemble_algo(name))


# --- fail-loud: unknown name ---
def test_assemble_unknown_raises_keyerror():
    with pytest.raises(KeyError) as ei:
        registry.assemble_algo("definitely_not_an_algo")
    assert "definitely_not_an_algo" in str(ei.value)


# --- fail-loud: non-callable factory ---
def test_register_algo_rejects_non_callable():
    with pytest.raises(TypeError):
        registry.register_algo("_bad", 42)
    # temp registration must not have landed
    assert "_bad" not in registry.list_algos()


# --- fail-loud: AlgorithmPreset rejects unknown kwargs (ownership drift guard) ---
def test_algorithm_preset_rejects_unknown_kwarg():
    with pytest.raises(TypeError):
        AlgorithmPreset(bogus_field=1)


# --- wm_window lives on the rollout component, not on CommandsCfg ---
def test_commands_cfg_has_no_wm_window():
    field_names = {f.name for f in dataclasses.fields(CommandsCfg)}
    assert "wm_window" not in field_names


# --- Phase 7 rule: no new gymnasium dependency ---
def test_src_tree_has_no_gymnasium_import():
    offenders = []
    for py in SRC_ROOT.rglob("*.py"):
        for i, line in enumerate(py.read_text().splitlines(), 1):
            s = line.strip()
            if s.startswith("import gymnasium") or s.startswith("from gymnasium"):
                offenders.append(f"{py.relative_to(SRC_ROOT)}:{i}: {line.strip()}")
    assert not offenders, "gymnasium imports found in src:\n" + "\n".join(offenders)

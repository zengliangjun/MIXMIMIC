"""Phase 8 T3: adapter projection + dual-source single-source convergence.

Guards AC-4:
* TR-3.1: after default assembly, the flat dual-source fields equal their
  config-side sources (``num_envs`` ← env.scene, ``goal_frames`` ←
  env.commands, ``hist`` ← env.observations, ``wm_window`` ← wm, ``lr`` ← wmrl).
* TR-3.2: a non-default wm / env / wmrl propagates to the flat preset — proving
  there is no second independent source for these fields.
* TR-3.3: ``env_cfg`` is assigned the env object; IO / runtime fields and the
  deprecated ``term_overrides`` alias keep ``AlgorithmPreset()`` defaults
  (untouched by projection).
* Extra: the adapter fails loud (TypeError) if a config carries a field not on
  ``AlgorithmPreset`` (ownership-table drift guard, spec G6).
"""
from __future__ import annotations

import dataclasses

import pytest

from mimic.config import AlgorithmPreset
from tasks.tracking.config.g1.env_cfg import (
    CommandsCfg,
    ObservationsCfg,
    SceneCfg,
    make_default_env_cfg,
)
from tasks.tracking.config.robots.g1.adapter import project_to_preset
from tasks.tracking.config.robots.g1.base import BaseEnvRLCfg, BaseWMRLCfg, BaseWMCfg
from tasks.tracking.config.robots.g1.g1_cfg import G1RobotCfg
from tasks.tracking.config.robots.g1.registry import assemble_algo, load_algo_configs

# The canonical sorted set of all migrated algorithms (Phase 9: 5 algos).
ALL_ALGOS = ["blinkmimic", "instanttrack", "nablamimic", "shac", "supermimic"]


def _project(**overrides):
    """project_to_preset with sensible defaults; override any slot via kwargs."""
    g1 = overrides.pop("g1", G1RobotCfg())
    env = overrides.pop("env", make_default_env_cfg())
    wm = overrides.pop("wm", BaseWMCfg())
    envrl = overrides.pop("envrl", BaseEnvRLCfg())
    wmrl = overrides.pop("wmrl", BaseWMRLCfg())
    meta = dict(task="tracking", robot="g1", dynamics="learned_wm", gradient="direct_bptt")
    meta.update(overrides)
    return project_to_preset(g1, env, wm, envrl, wmrl, **meta)


# --- TR-3.1: default dual-source convergence ---
@pytest.mark.parametrize("name", ALL_ALGOS)
def test_assemble_dual_source_fields_match_config_sources(name):
    preset = assemble_algo(name)
    bundle = load_algo_configs(name)
    assert preset.num_envs == bundle.env.scene.num_envs
    assert preset.goal_frames == bundle.env.commands.goal_frames
    assert preset.hist == bundle.env.observations.hist
    assert preset.wm_window == bundle.wm.wm_window
    assert preset.lr == bundle.wmrl.lr


# --- TR-3.2: non-default propagation (no second independent source) ---
def test_non_default_wm_window_propagates_to_flat_preset():
    preset = _project(wm=BaseWMCfg(wm_window=16))
    assert preset.wm_window == 16


def test_non_default_env_scene_propagates_to_flat_preset():
    env = dataclasses.replace(
        make_default_env_cfg(),
        scene=SceneCfg(num_envs=1024),
        commands=CommandsCfg(goal_frames=7),
        observations=ObservationsCfg(hist=20),
    )
    preset = _project(env=env)
    assert preset.num_envs == 1024
    assert preset.goal_frames == 7
    assert preset.hist == 20


def test_non_default_wmrl_lr_propagates_to_flat_preset():
    preset = _project(wmrl=BaseWMRLCfg(lr=9e-4))
    assert preset.lr == 9e-4


def test_non_default_envrl_backend_propagates_to_flat_preset():
    preset = _project(envrl=BaseEnvRLCfg(backend="jax_1gpu"))
    assert preset.backend == "jax_1gpu"


# --- TR-3.3: env_cfg assigned; IO fields untouched ---
def test_env_cfg_object_is_assigned_to_preset():
    env = make_default_env_cfg()
    preset = _project(env=env)
    assert preset.env_cfg is env  # the exact object, not a copy / None


def test_assemble_env_cfg_is_not_none_for_all_algos():
    for name in ALL_ALGOS:
        assert assemble_algo(name).env_cfg is not None


@pytest.mark.parametrize("name", ALL_ALGOS)
def test_assemble_env_cfg_equals_make_default_env_cfg(name):
    # Every migrated algo delegates its env_cfg entry-point to make_default_env_cfg
    # (the frozen fixture shows an identical env_cfg block across all algos). Guard
    # that the projection lands a populated, correct env config — value-equal to the
    # shared default, not None and not a stale AlgorithmPreset() default shell.
    assert assemble_algo(name).env_cfg == make_default_env_cfg()


def test_nablamimic_and_shac_gradient_projection():
    # nablamimic carries the perrow_clip_target action-target recipe; shac resets
    # to direct_bptt. The registry gradient metadata must project onto the preset
    # (single source — no second independent gradient field on AlgorithmPreset).
    assert assemble_algo("nablamimic").gradient == "perrow_clip_target"
    assert assemble_algo("shac").gradient == "direct_bptt"


def test_io_and_deprecated_fields_stay_at_preset_defaults():
    base = AlgorithmPreset()
    preset = assemble_algo("supermimic")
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
        "term_overrides",
    )
    for f in untouched:
        assert getattr(preset, f) == getattr(base, f), (
            f"{f} should keep the AlgorithmPreset() default, got {getattr(preset, f)!r}"
        )


def test_assemble_returns_a_fresh_copy_not_shared():
    a = assemble_algo("supermimic")
    b = assemble_algo("supermimic")
    assert a is not b
    # mutating one must not affect the other (with_overrides workflow)
    a2 = a.with_overrides(lr=1e-3)
    assert a2.lr == 1e-3
    assert b.lr == 2e-4


# --- fail-loud: ownership-table drift guard ---
def test_project_raises_on_config_field_not_on_preset():
    @dataclasses.dataclass
    class _DriftCfg:
        only_on_this_config: int = 1

    with pytest.raises(TypeError) as ei:
        project_to_preset(
            G1RobotCfg(),
            make_default_env_cfg(),
            _DriftCfg(),  # passed as wm: carries a field AlgorithmPreset lacks
            BaseEnvRLCfg(),
            BaseWMRLCfg(),
            task="tracking",
            robot="g1",
            dynamics="learned_wm",
            gradient="direct_bptt",
        )
    assert "only_on_this_config" in str(ei.value)
    assert "field-ownership table" in str(ei.value)

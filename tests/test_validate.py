"""Phase 1a: validate() rejects unported systems at startup with a clear hint (G6)."""

from __future__ import annotations

import pytest

from mimic.config import validate
from tasks.tracking.config.g1 import get_preset
from tasks.tracking.config.g1.env_cfg import (
    CommandsCfg,
    ObservationsCfg,
    SceneCfg,
    TerminationsCfg,
    TrackingEnvCfg,
)


def _base():
    return get_preset("supermimic")  # all-default, eager/adam — validates cleanly


def test_default_supermimic_validates():
    validate(_base())  # no raise


def test_instanttrack_and_blinkmimic_validate():
    # Phase 2: these presets now default to cuda_graph with its fused_adam + no_sync
    # hard deps on, so validate() accepts them (runtime CUDA capture is the runner's job).
    validate(get_preset("instanttrack"))
    validate(get_preset("blinkmimic"))


def test_unknown_dynamics_raises_value_error():
    with pytest.raises(ValueError):
        validate(_base().with_overrides(dynamics="bogus"))


def test_backend_cuda_graph_requires_hard_deps():
    # cuda_graph lands in 1b-2 but its capture hard deps (fused_adam + no_sync) must be enabled
    # (spec G6: no silent degradation). Missing either → fail-loud with a clear hint.
    with pytest.raises(NotImplementedError, match="fused_adam=True and no_sync=True"):
        validate(_base().with_overrides(backend="cuda_graph"))
    with pytest.raises(NotImplementedError, match="fused_adam=True and no_sync=True"):
        validate(_base().with_overrides(backend="cuda_graph", fused_adam=True))
    with pytest.raises(NotImplementedError, match="fused_adam=True and no_sync=True"):
        validate(_base().with_overrides(backend="cuda_graph", no_sync=True))
    # both hard deps enabled → validate accepts (runtime CUDA construction handled by the runner)
    validate(_base().with_overrides(backend="cuda_graph", fused_adam=True, no_sync=True))


def test_unknown_backend_rejected():
    with pytest.raises(ValueError):
        validate(_base().with_overrides(backend="tpu"))


@pytest.mark.parametrize("field", ["pi_opt", "wm_opt"])
def test_muon_accepted(field):
    # muon landed in Phase 1b-1 — validate no longer rejects it.
    validate(_base().with_overrides(**{field: "muon"}))  # no raise


def test_wm_mirror_accepted():
    # wm_mirror landed in Phase 1b-1 — validate no longer rejects it.
    validate(_base().with_overrides(wm_mirror=0.5))  # no raise


@pytest.mark.parametrize("field,val", [("wm_opt", "sgd"), ("pi_opt", "lars")])
def test_unknown_opt_rejected(field, val):
    with pytest.raises(ValueError):
        validate(_base().with_overrides(**{field: val}))


def test_pi_ema_accepted():
    # Phase 6 (T1): pi_ema > 0 is implemented (runner EMA + checkpoint pi_avg) —
    # validate no longer rejects it.
    validate(_base().with_overrides(pi_ema=0.995))  # no raise
    # the instanttrack / blinkmimic presets accept an explicit pi_ema override too
    validate(get_preset("instanttrack").with_overrides(pi_ema=0.995))
    validate(get_preset("blinkmimic").with_overrides(pi_ema=0.995))


def test_lr_decay_by_requires_lr_decay_ret():
    # Phase 6 (T4): mirrors instantTrack train.py L211 — a deadline is only
    # meaningful together with a return trigger.
    validate(_base().with_overrides(lr_decay_ret=0.75, lr_decay_by=1400))  # both set → accepted
    with pytest.raises(ValueError, match="lr_decay_by requires lr_decay_ret"):
        validate(_base().with_overrides(lr_decay_by=1400))  # lr_decay_ret defaults to 0
    # the full field group is accepted (and inert at defaults)
    validate(_base().with_overrides(lr_decay_ret=0.75, lr_decay_len=300,
                                    pi_anneal_len=3000, pi_anneal_min=0.1))


def test_zero_mirror_and_ema_allowed():
    validate(_base().with_overrides(wm_mirror=0.0, pi_ema=0.0))  # defaults — allowed


def test_backend_jax_accepted_when_jax_present():
    # jax_1gpu lands in Phase 1b-3 — validate accepts it when jax is importable.
    import importlib.util

    if importlib.util.find_spec("jax") is None:
        pytest.skip("jax not installed")
    validate(_base().with_overrides(backend="jax_1gpu"))  # no raise


def test_backend_jax_rejected_when_jax_missing(monkeypatch):
    # Spec G6 / NFR-2: fail loud with a phase hint if jax is absent (no silent
    # degradation). Simulate a jax-less environment by stubbing the spec finder.
    import importlib.util

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(NotImplementedError, match="jax"):
        validate(_base().with_overrides(backend="jax_1gpu"))


# --- Phase 3 (AC-6 / G6): L2 dynamics / gradient registry-backed validation ---

def test_exact_sim_dynamics_raises_not_implemented_with_unblock_hint():
    # spec Q1 / §3.2: exact_sim is deferred (nablaengine missing) — fail loud
    # with an unblock hint, do NOT silently fall back to learned_wm.
    with pytest.raises(NotImplementedError, match="nablaengine"):
        validate(_base().with_overrides(dynamics="exact_sim"))


def test_unknown_dynamics_value_error_names_registered_list():
    with pytest.raises(ValueError) as ei:
        validate(_base().with_overrides(dynamics="bogus"))
    assert "registered:" in str(ei.value)


def test_unknown_gradient_value_error_names_registered_list():
    with pytest.raises(ValueError) as ei:
        validate(_base().with_overrides(gradient="bogus"))
    assert "registered:" in str(ei.value)


def test_registered_gradient_values_accepted():
    validate(_base().with_overrides(gradient="direct_bptt"))
    validate(_base().with_overrides(gradient="perrow_clip_target"))


def test_negative_at_steps_rejected():
    with pytest.raises(ValueError, match="at_steps"):
        validate(_base().with_overrides(at_steps=-1))


@pytest.mark.parametrize("name", ["nablamimic", "shac"])
def test_phase3_presets_validate_clean(name):
    validate(get_preset(name))  # no raise — perrow/direct both registered


# --- Phase 4 (AC-4 / G6): unlanded backends fail loud with unblock hints ---

def test_backend_jax_multigpu_rejected_with_unblock_hint():
    # jax_multigpu (JaxPipelineRunner) is deferred — needs >=4 GPUs + mujoco.mjx.
    # Fail loud with a hint naming both unblock conditions; no silent fallback to
    # jax_1gpu / eager (this branch precedes the generic "unknown backend" check).
    with pytest.raises(NotImplementedError) as ei:
        validate(_base().with_overrides(backend="jax_multigpu"))
    msg = str(ei.value)
    assert "GPU" in msg       # unblock: >=4-GPU node
    assert "mujoco" in msg    # unblock: mujoco.mjx (real jax sim)


def test_exact_sim_rejection_still_present():
    # TR-4.2 regression guard: the exact_sim rejection (Phase 3) is preserved
    # alongside the new jax_multigpu branch — still raises NotImplementedError
    # naming nablaengine, not a generic ValueError.
    with pytest.raises(NotImplementedError, match="nablaengine"):
        validate(_base().with_overrides(dynamics="exact_sim"))


# --- Phase 7 (T7 / AC-8): env-cfg consistency rules fail-loud (spec G6 / NFR-5) ---

def test_env_cfg_none_skips_validation():
    # default preset carries env_cfg=None -> runtime uses make_default_env_cfg(),
    # which is valid by construction; validate must not require an env_cfg.
    validate(_base())  # no raise


def test_env_cfg_invalid_term_height_rejected():
    # TR-7.1: term_height <= 0 -> ValueError (fail-loud, not silent).
    bad = TrackingEnvCfg(terminations=TerminationsCfg(term_height=-1))
    with pytest.raises(ValueError, match="term_height"):
        validate(_base().with_overrides(env_cfg=bad))


def test_env_cfg_invalid_term_tilt_rejected():
    bad = TrackingEnvCfg(terminations=TerminationsCfg(term_tilt=0))
    with pytest.raises(ValueError, match="term_tilt"):
        validate(_base().with_overrides(env_cfg=bad))


def test_env_cfg_invalid_hist_rejected():
    bad = TrackingEnvCfg(observations=ObservationsCfg(hist=0))
    with pytest.raises(ValueError, match="observations.hist"):
        validate(_base().with_overrides(env_cfg=bad))


def test_env_cfg_invalid_scene_num_envs_rejected():
    bad = TrackingEnvCfg(scene=SceneCfg(num_envs=0))
    with pytest.raises(ValueError, match="num_envs"):
        validate(_base().with_overrides(env_cfg=bad))


def test_env_cfg_invalid_goal_frames_rejected():
    bad = TrackingEnvCfg(commands=CommandsCfg(goal_frames=0))
    with pytest.raises(ValueError, match="goal_frames"):
        validate(_base().with_overrides(env_cfg=bad))


def test_env_cfg_valid_custom_accepted():
    # legal per-component overrides pass validation (no silent rejection).
    good = TrackingEnvCfg(
        terminations=TerminationsCfg(term_height=0.3, term_tilt=0.7),
        observations=ObservationsCfg(hist=5),
        scene=SceneCfg(num_envs=1024),
        commands=CommandsCfg(goal_frames=8),
    )
    validate(_base().with_overrides(env_cfg=good))  # no raise


def test_invalid_wm_window_rejected():
    # Phase 8 (T5): wm_window moved out of env_cfg.commands into the per-algorithm
    # WMCfg; validate checks the projected flat field (always present).
    with pytest.raises(ValueError, match="wm_window"):
        validate(_base().with_overrides(wm_window=0))


def test_valid_wm_window_accepted():
    validate(_base().with_overrides(wm_window=8))  # no raise


def test_env_cfg_component_unknown_field_raises_type_error():
    # TR-7.2 regression guard: component cfg construction fail-loud on unknown
    # fields (dataclass TypeError) — consistent with T1 TR-1.2 / with_overrides.
    with pytest.raises(TypeError):
        ObservationsCfg(bogus_field=1)
    with pytest.raises(TypeError):
        TrackingEnvCfg(not_a_component=1)

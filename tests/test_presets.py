"""Phase 1a/2: preset registry; instanttrack/blinkmimic defaults are faithful for
all ported systems, with deferred annotations for the still-unported rest."""

from __future__ import annotations

import pytest

from mimic.config import validate
from tasks.tracking.config.g1 import DEFERRED_FLAGS, get_preset, list_presets


def test_new_presets_registered():
    names = list_presets()
    assert "supermimic" in names
    assert "instanttrack" in names
    assert "blinkmimic" in names
    # Phase 3 (AC-5): NablaMimic / SHAC alignment presets landed.
    assert "nablamimic" in names
    assert "shac" in names


def test_get_preset_copy_isolation():
    cfg = get_preset("instanttrack")
    cfg.lr = 1.23
    # mutating the returned copy must not touch the registry
    assert get_preset("instanttrack").lr != 1.23


def test_unknown_preset_raises_keyerror():
    # NB: "nablamimic" is a real preset since Phase 3 — use a genuinely unknown name.
    with pytest.raises(KeyError):
        get_preset("does_not_exist")


# AC-5: nablamimic / shac presets faithfully map NablaMimic configs/base/ours.args
# for every field AlgorithmPreset can carry (spec F6.1-F6.3).
_NABLAMIMIC_EXPECTED = {
    "lr": 2e-4,
    "horizon": 64,
    "num_envs": 4096,
    "utd": 0.4,
    "iterations": 400_000,
    "action_noise": 0.05,
    "critic_epochs": 5,
    "pi_clip_value": 0.1,
    "gradient": "perrow_clip_target",
    "act_cot_clip": 3,
    "at_steps": 8,
    "at_delta": 0.03,
    "dynamics": "learned_wm",   # exact_sim deferred (nablaengine missing)
    "backend": "eager",          # jax backend not wired to the gradient axis (F4.4)
}


def test_nablamimic_preset_fields_faithful():
    cfg = get_preset("nablamimic")
    for field, expected in _NABLAMIMIC_EXPECTED.items():
        assert getattr(cfg, field) == expected, f"nablamimic.{field}={getattr(cfg, field)!r}"


def test_shac_preset_disables_clip_and_target():
    cfg = get_preset("shac")
    # same training scale as nablamimic ...
    for field in ("lr", "horizon", "num_envs", "utd", "iterations",
                  "action_noise", "critic_epochs", "pi_clip_value",
                  "dynamics", "backend"):
        assert getattr(cfg, field) == _NABLAMIMIC_EXPECTED[field], f"shac.{field}"
    # ... but plain direct-BPTT policy gradient: clip + action-target disabled.
    assert cfg.gradient == "direct_bptt"
    assert cfg.act_cot_clip is None
    assert cfg.at_steps == 0
    assert cfg.at_delta == 0.0


def test_nablamimic_shac_deferred_flags_list_unported_systems():
    for name in ("nablamimic", "shac"):
        deferred = DEFERRED_FLAGS[name]
        assert deferred, f"{name}: deferred list must be non-empty (non-faithful hint)"
        # exact_sim is the headline deferred item (needs nablaengine — AC-9).
        assert any("exact_sim" in f and "nablaengine" in f for f in deferred)



# Fields copied verbatim from instantTrack / blinkmimic scripts/presets.sh for the
# subset shared by both presets (Phase 1b/2 core). Phase 6 fields are asserted in
# test_preset_phase6_fields_match_presets_sh (shared + the instanttrack-superset /
# blinkmimic-subset difference).
SUPPORTED_SUBSET = {
    "lr": 4e-4,
    "wm_batches": 5,
    "wm_hidden": (1024, 1024, 1024),
    "fail_reset": 0.3,
    "contact_reward": 0.25,
    "wm_structured": True,
    "pi_ref_skip": True,
    "wm_only_iters": 0,
    "bin_fix": True,
    "ref_contact_fix": True,
    "pi_batch": 2048,
    "pi_lr_mult": 4,
}


@pytest.mark.parametrize("name", ["instanttrack", "blinkmimic"])
def test_preset_fields_match_presets_sh_supported_subset(name):
    cfg = get_preset(name)
    for field, expected in SUPPORTED_SUBSET.items():
        assert getattr(cfg, field) == expected, f"{name}.{field}"


# §4.7 fields where blinkmimic [main] overrides the instantTrack defaults; the rest
# of the ported-systems defaults are shared by both presets.
_BLINK_OVERRIDES = {"iterations": 3500, "ckpt_every": 100, "ckpt_minutes": 0.0}
_INSTANT_OVERRIDES = {"ckpt_every": 2000, "ckpt_minutes": 3.0}


@pytest.mark.parametrize("name", ["instanttrack", "blinkmimic"])
def test_preset_faithful_defaults_for_ported_systems(name):
    # Phase 2 (spec §4.7 / AC-8): all ported systems default ON, matching source
    # presets.sh — no longer opt-in via CLI. Other numeric hyperparameters stay as
    # the migration mapped them (docs/03 §7 known differences, out of scope here).
    cfg = get_preset(name)
    assert cfg.backend == "cuda_graph"
    assert cfg.dynamics == "learned_wm"
    assert cfg.gradient == "direct_bptt"
    assert cfg.wm_opt == "muon"
    assert cfg.pi_opt == "muon"
    assert cfg.wm_mirror == 0.5          # source: --wm_mirror 0.5 (a batch share)
    assert cfg.fused_adam is True
    assert cfg.no_sync is True
    assert cfg.ckpt_light is True
    assert cfg.pi_ema == 0.995           # Phase 6 (T8): faithful to presets.sh
    extra = _BLINK_OVERRIDES if name == "blinkmimic" else _INSTANT_OVERRIDES
    for field, expected in extra.items():
        assert getattr(cfg, field) == expected, (name, field)


# Phase 6 (FR-13 / AC-10): fields where the two source presets AGREE (copied verbatim
# from both scripts/presets.sh), plus the fields where they DIFFER. instanttrack
# [instanttrack] is the full set; blinkmimic [main] is a strict subset (spec Q3) —
# it omits static_compile / overlap_* / pi_anneal_len / batch_goal_enc /
# eprobe_active and uses eprobe_async=20 (vs instanttrack's 10).
_P6_SHARED = {
    "pi_ema": 0.995, "fused_rot": True, "compile_more": True,
    "eprobe_share": 0.15, "eprobe_graph": True,
    "eprobe_start": 1000, "eprobe_every": 125, "eprobe_decay": 0.7,
    "graph_early": True, "collect_graph": True, "reset_masked": True,
    "lr_decay_ret": 0.75, "lr_decay_len": 300, "lr_decay_by": 1400,
}
_INSTANTTRACK_P6 = {
    "eprobe_async": 10,
    "static_compile": True,
    "overlap_collect": True, "overlap_wm": True, "overlap_critic": True,
    "pi_anneal_len": 3000, "batch_goal_enc": True, "eprobe_active": 372,
}
_BLINKMIMIC_P6 = {
    "eprobe_async": 20,
    "static_compile": False,
    "overlap_collect": False, "overlap_wm": False, "overlap_critic": False,
    "pi_anneal_len": 0, "batch_goal_enc": False, "eprobe_active": 0,
}


def test_preset_phase6_fields_match_presets_sh():
    """TR-8.1 / TR-8.2: every Phase-6 field is faithful to scripts/presets.sh,
    including the instanttrack-superset / blinkmimic-subset difference."""
    it = get_preset("instanttrack")
    bm = get_preset("blinkmimic")
    for field, expected in _P6_SHARED.items():
        assert getattr(it, field) == expected, f"instanttrack.{field}"
        assert getattr(bm, field) == expected, f"blinkmimic.{field}"
    for field, expected in _INSTANTTRACK_P6.items():
        assert getattr(it, field) == expected, f"instanttrack.{field}"
    for field, expected in _BLINKMIMIC_P6.items():
        assert getattr(bm, field) == expected, f"blinkmimic.{field}"
    # blinkmimic is a strict subset: every Phase-6 toggle it leaves off,
    # instanttrack turns on (spec Q3).
    for field in ("static_compile", "overlap_collect", "overlap_wm",
                  "overlap_critic", "batch_goal_enc"):
        assert getattr(bm, field) is False
        assert getattr(it, field) is True
    # CLI override can enable a blinkmimic-excluded field and validate passes (Q3).
    validate(bm.with_overrides(overlap_critic=True, overlap_wm=True))
    validate(bm.with_overrides(pi_anneal_len=100))


def test_deferred_flags_annotation():
    # Phase 6 (AC-10): instanttrack / blinkmimic are 100% faithful → nothing deferred.
    assert DEFERRED_FLAGS["supermimic"] == []
    assert DEFERRED_FLAGS["instanttrack"] == []
    assert DEFERRED_FLAGS["blinkmimic"] == []
    # only nablamimic / shac still carry deferred items (exact_sim needs nablaengine).
    for name in ("nablamimic", "shac"):
        deferred = DEFERRED_FLAGS[name]
        assert deferred, f"{name}: deferred list must be non-empty (non-faithful hint)"
        assert any("exact_sim" in f and "nablaengine" in f for f in deferred)


def test_list_presets_cli_shows_new_presets_and_deferred(capsys):
    from mimic.train import main
    rc = main(["--list-presets"])
    assert rc == 0
    out = capsys.readouterr().out
    for name in ("supermimic", "instanttrack", "blinkmimic", "nablamimic", "shac"):
        assert name in out
    assert "deferred" in out
    assert "later phase" in out

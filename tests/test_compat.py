"""Phase 2 (AC-5): reference-checkpoint compatibility (instantTrack / blinkmimic).

Pure unit tests over ``mimic.compat`` — no GPU, no env, no training loop. Validates
that old flat-args checkpoints are reverse-mapped correctly and that removed /
architecture-changing switches are rejected rather than silently ignored.

Skipped per spec §6: exhaustive per-key mapping matrix (the faithful subset is
covered) and end-to-end loading of a real reference ``.pt`` (requires fetching a
checkpoint artifact; net-shape mismatch already fails loudly via G6).
"""

from __future__ import annotations

import pytest

from mimic.compat import PRUNED_OFF, check_pruned, old_args_to_preset


# A faithful slice of instantTrack's flat args (vars(args) of the reference
# train.py), as it would be serialized into an old ckpt["args"].
INSTANTTRACK_FLAT = {
    "lr": 4e-4,
    "wm_batches": 4,
    "wm_hidden": "1024,1024,1024",   # reference argparse: type=str, comma-joined
    "fail_reset": 100,
    "contact_reward": 0.02,
    "wm_structured": True,
    "pi_ref_skip": True,
    "wm_only_iters": 1000,
    "bin_fix": True,
    "ref_contact_fix": True,
    "pi_batch": 4096,
    "pi_lr_mult": 0.05,
    "wm_opt": "muon",
    "pi_opt": "adam",
    "wm_mirror": True,
    "fused_adam": True,
    "no_sync": True,
    "cuda_graph": True,
    "ckpt_light": True,
    "ckpt_every": 2000,
    "ckpt_minutes": 3.0,
    "iterations": 3500,
    "num_envs": 64,
    "horizon": 4,
    "pi_ema": 0.995,                  # training-time flag: not mapped (eval-only rebuild)
    "eprobe_active": 372,             # training-time flag: not mapped (eval-only rebuild)
}


def test_old_args_to_preset_maps_key_fields():
    cfg = old_args_to_preset(INSTANTTRACK_FLAT)
    assert cfg.lr == 4e-4
    assert cfg.wm_hidden == (1024, 1024, 1024)         # comma-string -> tuple
    assert cfg.wm_opt == "muon"
    assert cfg.pi_opt == "adam"
    assert cfg.wm_mirror is True and cfg.fused_adam is True and cfg.no_sync is True
    assert cfg.ckpt_light is True
    assert cfg.backend == "cuda_graph"                  # --cuda_graph flag -> backend
    assert cfg.ckpt_every == 2000 and cfg.ckpt_minutes == 3.0
    # old_args_to_preset only maps the eval-relevant subset (pi_ema / eprobe are
    # training-time and don't affect eval weight loading); the flat 0.995 is NOT
    # carried over (cfg.pi_ema stays at its field default 0.0) and construction doesn't raise
    assert cfg.pi_ema == 0.0


def test_old_args_accepts_list_or_tuple_widths():
    flat = dict(INSTANTTRACK_FLAT, wm_hidden=[512, 512])
    cfg = old_args_to_preset(flat)
    assert cfg.wm_hidden == (512, 512)


def test_unknown_non_critical_keys_ignored():
    flat = dict(INSTANTTRACK_FLAT, some_future_field=42, another_str="x")
    cfg = old_args_to_preset(flat)   # must not raise
    assert cfg.lr == 4e-4


def test_check_pruned_ignores_off_values():
    # every pruned switch present at its off value -> not an error
    flat = {k: v for k, v in PRUNED_OFF.items() if v is not None}
    check_pruned(flat, nets_only=True)        # no raise
    check_pruned(flat, nets_only=False)       # no raise


def test_check_pruned_rejects_non_off_net_switch():
    flat = {"pi_arch": "transformer"}         # net-changing, off value is "mlp"
    with pytest.raises(ValueError, match="does not have"):
        check_pruned(flat, nets_only=True)


def test_check_pruned_nets_only_ignores_training_switch():
    # a removed *training* switch at non-off value is fine for eval (nets_only)
    flat = {"actor_lam": 0.9}
    check_pruned(flat, nets_only=True)        # no raise
    # ... but rejected when recomputing the training objective
    with pytest.raises(ValueError, match="does not have"):
        check_pruned(flat, nets_only=False)


def test_old_args_to_preset_rejects_arch_incompatible_ckpt():
    flat = dict(INSTANTTRACK_FLAT, pi_arch="transformer")
    with pytest.raises(ValueError, match="does not have"):
        old_args_to_preset(flat)

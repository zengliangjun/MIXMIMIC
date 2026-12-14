"""AMP style reward: features, expert pairs, discriminator update, blending.

The AMP subsystem is default-off and must be bit-exact inert when disabled; when
enabled it mirrors ``supermimic.amp`` (same feature layout / loss / blend). These
tests build the g1 kinematics from the real spec (the expert clips store all 30
bodies) and a tiny synthetic expert directory so no training run is needed.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from mimic.config import AlgorithmPreset, cfg_from_dict, cfg_to_dict, validate
from mimic.rl.amp import (
    AmpFeatureExtractor,
    AmpTrainer,
    amp_profile_overrides,
    body_features,
    build_amp,
    list_amp_profiles,
    load_expert_pairs,
)
from mimic.rl.amp.normalizer import FeatureNormalizer
from mimicenv.robots import get_robot
from mimicore.buffer import ReplayBuffer
from mimicore.kinematics import Kinematics
from mimicore.state import flatten_state


def _kin() -> Kinematics:
    return Kinematics(get_robot("g1"), "cpu")


def _write_expert_dir(tmp_path, frames: int = 8, fps: float = 50.0, bodies: int = 30):
    rng = np.random.default_rng(0)
    quat = np.zeros((frames, bodies, 4), np.float32)
    quat[..., 0] = 1.0
    np.savez(
        tmp_path / "clip.npz",
        fps=np.array([fps]),
        body_pos_w=rng.normal(size=(frames, bodies, 3)).astype(np.float32),
        body_quat_w=quat,
        body_lin_vel_w=rng.normal(size=(frames, bodies, 3)).astype(np.float32),
        body_ang_vel_w=rng.normal(size=(frames, bodies, 3)).astype(np.float32),
    )
    return str(tmp_path)


def _amp_preset(expert_dir: str) -> AlgorithmPreset:
    return AlgorithmPreset(
        amp_enabled=True,
        amp_expert_dir=expert_dir,
        amp_disc_hidden=(16, 8),
        amp_batch=4,
    )


def _buffer(num_j: int = 29, n: int = 4, t: int = 8) -> ReplayBuffer:
    buf = ReplayBuffer(t, n, "cpu", num_j, 1)
    ident = torch.eye(3)
    for i in range(t):
        S = (torch.randn(n, 3), ident.expand(n, 3, 3).clone(), torch.randn(n, 3),
             torch.randn(n, 3), torch.randn(n, num_j), torch.randn(n, num_j))
        flat = flatten_state(S)
        buf.add({
            "s": flat, "s1": flat, "a": torch.randn(n, num_j),
            "a_prev": torch.randn(n, num_j), "xi": torch.zeros(n, 1),
            "r": torch.zeros(n), "f": torch.zeros(n, dtype=torch.long),
            "ep_step": torch.full((n,), i, dtype=torch.int32),
            "done": torch.zeros(n, dtype=torch.bool),
            "cut": torch.zeros(n, dtype=torch.bool),
        })
    return buf


# ---------------------------------------------------------------- features
def test_feature_dim_and_anchor_body_is_identity():
    kin = _kin()
    anchor = "torso_link"
    bodies = (anchor,)
    fx = AmpFeatureExtractor(kin, tuple(get_robot("g1").tracked_bodies), bodies, anchor, "cpu")
    assert fx.dim == 15

    q = torch.zeros(3, 29)
    S = (torch.randn(3, 3), torch.eye(3).expand(3, 3, 3).clone(), torch.randn(3, 3),
         torch.randn(3, 3), q, torch.zeros(3, 29))
    feat = fx.from_state(S)
    assert feat.shape == (3, 15)
    # anchor relative to itself: zero position, identity rotation's first two columns
    torch.testing.assert_close(feat[:, :3], torch.zeros(3, 3))
    torch.testing.assert_close(feat[:, 3:9], torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]).expand(3, 6))


def test_body_features_relative_math():
    pos = torch.zeros(1, 2, 3)
    pos[0, 1] = torch.tensor([1.0, 2.0, 3.0])
    rot = torch.eye(3).expand(1, 2, 3, 3).clone()
    lin = torch.zeros(1, 2, 3)
    ang = torch.zeros(1, 2, 3)
    feat = body_features(pos, rot, lin, ang, torch.tensor([1]), 0)
    torch.testing.assert_close(feat[0, :3], torch.tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(feat[0, 3:9], torch.tensor([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]))


# ---------------------------------------------------------------- experts
def test_expert_pairs_are_consecutive(tmp_path):
    kin = _kin()
    dir_ = _write_expert_dir(tmp_path)
    bodies = tuple(b for b in get_robot("g1").tracked_bodies if b != "torso_link")
    pairs = load_expert_pairs(dir_, tuple(kin.body_names), bodies, "torso_link", 0.02, "cpu")
    assert len(pairs) == 1
    a, b = pairs.sample(4)
    assert a.shape == b.shape == (4, 13 * 15)
    assert torch.isfinite(a).all() and torch.isfinite(b).all()


def test_expert_fps_mismatch_raises(tmp_path):
    kin = _kin()
    dir_ = _write_expert_dir(tmp_path, fps=30.0)
    bodies = tuple(b for b in get_robot("g1").tracked_bodies if b != "torso_link")
    with pytest.raises(ValueError, match="fps"):
        load_expert_pairs(dir_, tuple(kin.body_names), bodies, "torso_link", 0.02, "cpu")


# ---------------------------------------------------------------- normalizer
def test_normalizer_state_roundtrip_and_clip():
    n = FeatureNormalizer(5)
    n.update(torch.randn(32, 5) * 3 + 1)
    state = n.state_dict()
    assert state["var"].dtype == torch.float64
    other = FeatureNormalizer(5)
    other.load_state_dict(state)
    torch.testing.assert_close(other._mean_t, n._mean_t)
    out = n.normalize_torch(torch.full((1, 5), 1e6), "cpu")
    torch.testing.assert_close(out, torch.full((1, 5), 10.0))


# ---------------------------------------------------------------- trainer
def test_amp_trainer_update_and_blend(tmp_path):
    kin = _kin()
    preset = _amp_preset(_write_expert_dir(tmp_path))
    trainer = build_amp(preset, get_robot("g1"), kin, "cpu")
    assert isinstance(trainer, AmpTrainer)

    metrics = trainer.update(_buffer())
    assert set(metrics) == {
        "Amp/discriminator_loss", "Amp/gradient_penalty",
        "Amp/policy_score", "Amp/expert_score",
    }
    assert all(np.isfinite(v) for v in metrics.values())
    assert trainer.updates == 1

    H, B = 3, 4
    S0 = (torch.randn(B, 3), torch.eye(3).expand(B, 3, 3).clone(), torch.randn(B, 3),
          torch.randn(B, 3), torch.randn(B, 29), torch.randn(B, 29))
    Ss = [(torch.randn(B, 3), torch.eye(3).expand(B, 3, 3).clone(), torch.randn(B, 3),
           torch.randn(B, 3), torch.randn(B, 29), torch.randn(B, 29)) for _ in range(H)]
    task = torch.randn(H * B, requires_grad=True)
    blended = trainer.blend_reward(task, S0, Ss)
    assert blended.shape == task.shape
    assert torch.isfinite(blended).all()
    # The style term is a constant; the task term must keep its graph so the
    # policy gradient still flows (scaled by lerp).
    blended.sum().backward()
    torch.testing.assert_close(task.grad, torch.full_like(task, trainer.lerp))

    sd = trainer.state_dict()
    clone = build_amp(preset, get_robot("g1"), kin, "cpu")
    clone.load_state_dict(sd)
    assert clone.updates == trainer.updates
    torch.testing.assert_close(
        clone.discriminator.amp_linear.weight, trainer.discriminator.amp_linear.weight
    )


# ---------------------------------------------------------------- config
def test_amp_default_off_and_roundtrip():
    cfg = AlgorithmPreset()
    assert cfg.amp_style.amp_enabled is False
    assert build_amp(cfg, get_robot("g1"), _kin(), "cpu") is None
    d = cfg_to_dict(cfg)
    assert d["amp_enabled"] is False
    assert cfg_from_dict(d) == cfg


def test_validate_requires_expert_dir_when_enabled():
    cfg = AlgorithmPreset(amp_enabled=True)
    with pytest.raises(ValueError, match="amp_expert_dir"):
        validate(cfg)


def test_validate_rejects_bad_lerp():
    cfg = AlgorithmPreset(amp_enabled=True, amp_expert_dir="/tmp/x", amp_task_lerp=1.5)
    with pytest.raises(ValueError, match="amp_task_lerp"):
        validate(cfg)


# ---------------------------------------------------------------- profiles
def test_amp_profiles_registry():
    names = list_amp_profiles()
    assert {"default", "walk", "recovery"} <= set(names)
    walk = amp_profile_overrides("walk")
    assert walk["amp_expert_dir"].endswith("WalkandRun")
    # A profile carries every AMP knob, not just the directory.
    assert walk["amp_reward_coef"] == 0.1
    assert walk["amp_task_lerp"] == 0.75
    assert walk["amp_anchor_name"] == "torso_link"
    assert walk["amp_body_names"] == ()
    assert amp_profile_overrides("recovery")["amp_expert_dir"].endswith("Recovery")
    with pytest.raises(KeyError, match="unknown AMP profile"):
        amp_profile_overrides("nope")

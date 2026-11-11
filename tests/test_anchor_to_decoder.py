"""Phase 10 Batch 2 / AC-6 (anchor_to_decoder): route the goal's 6-D anchor-relative
root-orientation tail to the policy decoder, bypassing the encoder + goal_norm.

Faithful port of NablaMimic ``env.GOAL_ANCHOR`` / ``nets.actor_apply`` (source
``--anchor-to-decoder``):

* ``goal_dim`` grows by 6 when on (NablaMimic ``env.goal_dim = FUTURE*GOAL_FRAME_DIM + 6``);
* the tail is ``mat_to_6d(R^T @ root_R[f])`` — identical to ``observations.root_ori_6d``
  and the last 6 dims of the policy observation (``sensing.raw_obs``);
* ``Policy.encode`` sees only ``goal[..., :-6]`` (normalized); ``Policy.forward``
  concatenates ``goal[..., -6:]`` into the decoder input (raw, unnormalized);
* a resume across the on/off toggle is rejected via ``structural_signature`` (AC-6).

NFR-1 guard: with the flag off (default for shac / supermimic / instanttrack /
blinkmimic) the architecture and forward path are byte-identical to pre-Batch-2.
"""

from __future__ import annotations

import pytest
import torch

from mimic.assemble import build_runner
from mimic.config import cfg_to_dict, validate
from tasks.tracking.config.g1 import get_preset
from tasks.tracking.mdp import observations as O
from tasks.tracking.rl.checkpoint import assert_resume_compatible, structural_signature
from tasks.tracking.rl.nets import Policy, run_mlp

DEV = "cpu"
_TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=32, wm_batch=32, wm_batches=1, warmup_steps=8, buffer_steps=64,
    horizon=4, seed=0,
)


def _build(preset: str, **overrides):
    return build_runner(preset, backend="eager", device=DEV,
                        overrides={**_TINY, **overrides})


# --------------------------------------------------------------------------- defaults
@pytest.mark.parametrize("preset, expected", [
    ("nablamimic", True),   # faithful NablaMimic default
    ("shac", False),        # counter-override back to base
    ("supermimic", False),  # unchanged algo: default off
    ("instanttrack", False),
    ("blinkmimic", False),
])
def test_preset_default_anchor_to_decoder(preset, expected):
    cfg = get_preset(preset)
    assert cfg.anchor_to_decoder is expected, preset


def test_validate_accepts_toggle():
    validate(get_preset("nablamimic").with_overrides(anchor_to_decoder=True))
    # nablamimic default has enc_hoist=True, which requires anchor → clear both together
    validate(get_preset("nablamimic").with_overrides(anchor_to_decoder=False, enc_hoist=False))
    validate(get_preset("supermimic").with_overrides(anchor_to_decoder=True))


# --------------------------------------------------------------------------- architecture (ON)
def test_policy_architecture_on():
    r = _build("nablamimic")
    pi = r.pi
    assert pi.anchor_k == 6
    ref_dim = r.motion.goal_dim(r.K)
    assert pi.enc[0].in_features == ref_dim                     # encoder sees ref part only
    assert pi.dec[0].in_features == 32 + r.mdp.obs_dim * r.Hh + 6  # decoder gets the tail
    assert pi.goal_norm.mean.numel() == ref_dim                 # norm covers ref part only
    # zero marker param (never trained), matching NablaMimic p["anchor_dec"]
    assert pi.anchor_dec is not None
    assert pi.anchor_dec.shape == (6,)
    assert torch.all(pi.anchor_dec == 0)


def test_goal_width_plus_six_tail_equals_root_ori_6d():
    r = _build("nablamimic")
    K, J = r.K, r.J
    f = torch.randint(0, 50, (4,))
    R = torch.eye(3).expand(4, 3, 3).clone()
    ref_dim = r.motion.goal_dim(K)
    g = r._goal(f, R)
    assert g.shape[-1] == ref_dim + 6, g.shape
    # the leading ref part is motion.goal verbatim
    assert torch.equal(g[..., :ref_dim], r.motion.goal(f, K))
    # the tail equals motion.anchor_rel_6d AND observations.root_ori_6d
    tail = r.motion.anchor_rel_6d(R, f)
    assert torch.equal(g[..., ref_dim:], tail)
    S = (torch.zeros(4, 3), R, torch.zeros(4, 3), torch.zeros(4, 3),
         torch.zeros(4, J), torch.zeros(4, J))
    assert torch.equal(tail, O.root_ori_6d(S, r.motion, f, a=None, a_prev=None, xi=None))


def test_forward_on_anchor_bypasses_encoder_and_norm():
    r = _build("nablamimic")
    pi = r.pi
    ref_dim = r.motion.goal_dim(r.K)
    f = torch.randint(0, 50, (4,))
    R = torch.eye(3).expand(4, 3, 3).clone()
    full = r._goal(f, R)
    seen = {}
    orig_encode = pi.encode

    def spy_encode(goal):
        seen["encode_in"] = goal.shape[-1]
        return orig_encode(goal)

    pi.encode = spy_encode  # instance attr shadows the bound method
    oh = torch.randn(4, r.Hh, r.mdp.obs_dim)
    out = pi(oh, full)
    assert seen["encode_in"] == ref_dim, "encoder must receive goal[..., :-6] (ref part only)"
    assert out.shape == (4, r.J)
    assert torch.isfinite(out).all()
    # update_goal_norm feeds only the ref part (no shape mismatch on the norm)
    pi.update_goal_norm(full)
    assert pi.goal_norm.count.item() > 0


# --------------------------------------------------------------------------- byte-identical OFF (NFR-1)
def test_off_architecture_matches_pre_batch2():
    r = _build("supermimic")
    pi = r.pi
    assert pi.anchor_k == 0
    assert pi.anchor_dec is None
    full_dim = r.motion.goal_dim(r.K)
    assert pi.enc[0].in_features == full_dim
    assert pi.dec[0].in_features == 32 + r.mdp.obs_dim * r.Hh
    assert pi.goal_norm.mean.numel() == full_dim
    assert "anchor_dec" not in pi.state_dict()


def test_off_forward_matches_reference_path():
    """anchor_to_decoder=False → forward is exactly the original encode/decode path."""
    r = _build("supermimic")
    pi = r.pi
    torch.manual_seed(1)
    oh = torch.randn(4, r.Hh, r.mdp.obs_dim)
    goal = r.motion.goal(torch.randint(0, 50, (4,)), r.K)
    out = pi(oh, goal)
    # reference (pre-Batch-2) path: z = tanh(enc(goal_norm(goal))); a = dec(cat(z, o))
    z = torch.tanh(run_mlp(pi.enc, pi.goal_norm(goal), pi.amp))
    o = pi.obs_norm(oh).flatten(-2)
    ref = run_mlp(pi.dec, torch.cat((z, o), -1), pi.amp)
    assert torch.equal(out, ref)


def test_off_goal_is_motion_goal_verbatim():
    r = _build("supermimic")
    f = torch.randint(0, 50, (4,))
    R = torch.eye(3).expand(4, 3, 3).clone()
    assert torch.equal(r._goal(f, R), r.motion.goal(f, r.K))


def test_off_update_goal_norm_delegates_directly():
    r = _build("supermimic")
    pi = r.pi
    g = r.motion.goal(torch.randint(0, 50, (4,)), r.K)
    before = pi.goal_norm.count.item()
    pi.update_goal_norm(g)
    # count advanced exactly as goal_norm.update(g) would
    assert pi.goal_norm.count.item() == before + 4


# --------------------------------------------------------------------------- end-to-end
def _collect_update(runner):
    stats = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    runner.collect(8, stats)
    loss, _v, _r, gn, _c = runner.policy_update()
    return loss, gn


@pytest.mark.parametrize("preset", ["nablamimic", "supermimic", "shac"])
def test_collect_policy_update_finite(preset):
    r = _build(preset)
    loss, gn = _collect_update(r)
    assert torch.isfinite(loss), (preset, loss)
    assert torch.isfinite(gn), (preset, gn)


def test_batch_goal_enc_with_anchor_finite():
    """batch_goal_enc pre-encodes ref-only goals; the anchor tail is added per-step
    in the decoder (enc_hoist-like). Must stay finite."""
    r = _build("nablamimic", batch_goal_enc=True)
    loss, gn = _collect_update(r)
    assert torch.isfinite(loss) and torch.isfinite(gn)


# --------------------------------------------------------------------------- checkpoint gate (AC-6)
def test_structural_signature_includes_anchor_to_decoder():
    on = _build("nablamimic").cfg
    off = _build("nablamimic", anchor_to_decoder=False, enc_hoist=False).cfg
    sig_on, sig_off = structural_signature(on), structural_signature(off)
    assert sig_on != sig_off, "toggle must change the structural signature"
    # anchor_to_decoder sits right after pi_ref_skip in the tuple
    assert sig_on[5] is True and sig_off[5] is False


def test_resume_cross_toggle_rejected():
    on = _build("nablamimic")
    off = _build("nablamimic", anchor_to_decoder=False, enc_hoist=False)
    ck_on = {"args": {**cfg_to_dict(on.cfg), "preset_name": "nablamimic"}}
    # same toggle → compatible
    assert_resume_compatible(on.cfg, ck_on)  # must not raise
    # opposite toggle → rejected (AC-6)
    with pytest.raises(ValueError, match="structure mismatch"):
        assert_resume_compatible(off.cfg, ck_on)
    ck_off = {"args": {**cfg_to_dict(off.cfg), "preset_name": "nablamimic"}}
    with pytest.raises(ValueError, match="structure mismatch"):
        assert_resume_compatible(on.cfg, ck_off)


# --------------------------------------------------------------------------- fail-loud (NFR-5)
def test_validate_rejects_enc_hoist_without_anchor():
    with pytest.raises((ValueError, AssertionError)):
        validate(get_preset("supermimic").with_overrides(enc_hoist=True))

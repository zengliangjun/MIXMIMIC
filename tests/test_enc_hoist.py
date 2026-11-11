"""Phase 10 Batch 2 / AC-7 (enc_hoist): hoist the window's goal-encoder outputs into a
single batched call before the serial imagined rollout, reusing them per step.

Faithful port of NablaMimic ``--enc_hoist`` (``train.make_rollout`` L102-124): with
``anchor_to_decoder`` the encoder only sees the reference goal, so it can be evaluated
once for the whole window off the serial chain. MIXMIMIC already has the identical
precompute under the generic ``batch_goal_enc`` flag (used by instantTrack);
``enc_hoist`` selects the same path (``runner.policy_update``) and additionally
requires ``anchor_to_decoder`` via ``validate()``.

AC-7: on identical inputs, ``enc_hoist="on"`` and ``enc_hoist="off"`` produce
numerically identical policy outputs (≤1e-6). ``sample_valid_starts`` guarantees
``f + HZ <= clip_end`` and the imagined rollout never resets mid-window, so the
precomputed ``Z[t] = encode(goal(f+t))`` matches each step's per-step encode exactly.
"""

from __future__ import annotations

import pytest
import torch

from mimic.assemble import build_runner
from mimic.config import validate
from mimicore.state import unflatten_state
from tasks.tracking.config.g1 import get_preset

DEV = "cpu"
_TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=8, wm_batch=8, wm_batches=1, warmup_steps=8, buffer_steps=64,
    horizon=6, seed=0,
)


def _build(preset: str, **overrides):
    torch.manual_seed(0)  # identical weight init across on/off builds
    return build_runner(preset, backend="eager", device=DEV,
                        overrides={**_TINY, **overrides})


def _rollout_actions(runner, B: int) -> torch.Tensor:
    """Replicate policy_update's imagined rollout and return the per-step actions."""
    s, h = runner.sample_valid_starts(B)
    S = unflatten_state(s["s"])
    xi, f, a_prev = s["xi"], s["f"], s["a_prev"]
    xi_n = runner.normalize_xi(xi)
    with torch.no_grad():
        o_hist = runner.mdp.obs(unflatten_state(h["s"]), h["a_prev"], h["xi"], h["f"])
    o_hist = runner.mdp.add_noise(o_hist)
    g = runner._goal(f, S[1])
    cfg = runner.cfg
    Z = None
    if cfg.batch_goal_enc or cfg.enc_hoist:
        F = f.unsqueeze(0) + torch.arange(runner.HZ, device=f.device, dtype=f.dtype).unsqueeze(1)
        G_all = runner.motion.goal(F.flatten(), runner.K).view(runner.HZ, B, -1)
        Z = runner.pi.encode(G_all)
    As = []
    for t in range(runner.HZ):
        S, a_prev, o_hist, f, g = runner._imag_step(
            S, o_hist, a_prev, f, xi, xi_n, g, None if Z is None else Z[t])
        As.append(a_prev)
    return torch.stack(As)


# --------------------------------------------------------------------------- defaults
@pytest.mark.parametrize("preset, expected", [
    ("nablamimic", True),   # faithful ours.args
    ("shac", False),        # counter-override
    ("supermimic", False),  # unchanged algos: default off
    ("instanttrack", False),
    ("blinkmimic", False),
])
def test_preset_default_enc_hoist(preset, expected):
    assert get_preset(preset).enc_hoist is expected, preset


def test_validate_rejects_enc_hoist_without_anchor():
    with pytest.raises((ValueError, AssertionError)):
        validate(get_preset("supermimic").with_overrides(enc_hoist=True))


def test_validate_accepts_enc_hoist_with_anchor():
    validate(get_preset("nablamimic"))  # anchor=True, enc_hoist=True


# --------------------------------------------------------------------------- equivalence (AC-7)
def test_enc_hoist_on_off_numerically_identical():
    """enc_hoist on vs off → identical imagined-rollout actions (≤1e-6)."""
    ron = _build("nablamimic", enc_hoist=True)
    roff = _build("nablamimic", enc_hoist=False)
    assert ron.cfg.enc_hoist and not roff.cfg.enc_hoist
    # both share anchor_to_decoder=True → identical Policy architecture & weights
    assert ron.pi.anchor_k == roff.pi.anchor_k == 6
    empty = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    # identical buffers + sampled starts across on/off → isolate the precompute diff
    torch.manual_seed(111)
    ron.collect(64, dict(empty))
    torch.manual_seed(111)
    roff.collect(64, dict(empty))

    B = 8
    torch.manual_seed(7)
    a_on = _rollout_actions(ron, B)
    torch.manual_seed(7)
    a_off = _rollout_actions(roff, B)

    diff = (a_on - a_off).abs().max().item()
    assert diff <= 1e-6, f"enc_hoist on/off not equivalent: max|Δ|={diff:.3e}"


def test_enc_hoist_off_does_not_precompute():
    """enc_hoist=False leaves Z=None (per-step encode) → zero overhead for off-path."""
    r = _build("nablamimic", enc_hoist=False, batch_goal_enc=False)
    # monkeypatch pi.encode to record whether it is called in a batched precompute
    calls = {"n": 0}
    orig = r.pi.encode

    def spy(g):
        calls["n"] += 1
        return orig(g)

    empty = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    r.collect(32, dict(empty))
    r.pi.encode = spy  # install after collect: only count rollout encodes
    torch.manual_seed(3)
    _rollout_actions(r, 4)
    # with Z=None, _imag_step calls encode once per step (HZ calls), no batched call
    assert calls["n"] == r.HZ, calls["n"]


def test_enc_hoist_on_precomputes_once():
    """enc_hoist=True → a single batched encode for the whole window; _imag_step
    then skips encode entirely (uses precomputed Z[t])."""
    r = _build("nablamimic", enc_hoist=True, batch_goal_enc=False)
    calls = {"n": 0, "last_shape": None}
    orig = r.pi.encode

    def spy(g):
        calls["n"] += 1
        calls["last_shape"] = tuple(g.shape)
        return orig(g)

    empty = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    r.collect(32, dict(empty))
    r.pi.encode = spy  # install after collect: only count the rollout's precompute
    torch.manual_seed(3)
    _rollout_actions(r, 4)
    # exactly one batched encode call (shape (HZ*B, ref_dim)) in the rollout
    assert calls["n"] == 1, calls
    assert calls["last_shape"] == (r.HZ, 4, r.motion.goal_dim(r.K)), calls["last_shape"]


def test_enc_hoist_and_batch_goal_enc_compose():
    """Both flags true → still a single precompute (OR condition), no double work."""
    r = _build("nablamimic", enc_hoist=True, batch_goal_enc=True)
    empty = {"r": [], "ep_len": [], "ep_ret": [], "term": [], "done": []}
    r.collect(32, dict(empty))
    loss, _v, _r, gn, _c = r.policy_update()
    assert torch.isfinite(loss) and torch.isfinite(gn)

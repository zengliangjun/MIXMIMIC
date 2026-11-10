"""Phase 1a: term overrides keep the sim and imagined reward paths numerically equal.

``apply_term_overrides`` mutates BOTH ``terms`` (sim path: ``eval_terms`` +
``reward_weights``) and ``mdp.cfg`` (imagined path: ``mdp.reward``). This test
guards that contract: after an override the two paths still agree, the value
actually moved relative to the default, and unknown keys raise loudly.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

import mimicore.mdp_eval as meval
import mimicore.rotations as rot
from tasks.tracking.config.g1 import build_g1_runtime
from tasks.tracking.config.g1.term_overrides import ALLOWED_KEYS, apply_term_overrides

dev = "cuda" if torch.cuda.is_available() else "cpu"

assert_close_fp32 = lambda x, y: torch.testing.assert_close(x, y, rtol=2e-5, atol=2e-5)  # noqa: E731


def _rand_state(B, J):
    q = torch.randn(B, 4, device=dev, dtype=torch.float32)
    q = q / q.norm(dim=-1, keepdim=True)
    R = rot.quat_to_mat(q)
    return (
        torch.randn(B, 3, device=dev), R, torch.randn(B, 3, device=dev),
        torch.randn(B, 3, device=dev), torch.randn(B, J, device=dev),
        torch.randn(B, J, device=dev),
    )


@pytest.fixture
def runtime():
    """A fresh G1 runtime (terms + mdp) per test, since overrides mutate in place."""
    spec, kin, motion, layout, mdp, sim_cfg, terms = build_g1_runtime(dev)
    return {"spec": spec, "kin": kin, "motion": motion, "layout": layout,
            "mdp": mdp, "terms": terms, "J": spec.num_joints}


def _inputs(rt, seed):
    torch.manual_seed(seed)
    B = 8
    J = rt["J"]
    S = _rand_state(B, J)
    m = rt["motion"]
    f = torch.randint(0, m.num_frames, (B,), device=dev)
    a = torch.randn(B, J, device=dev)
    a_prev = torch.randn(B, J, device=dev)
    xi = torch.randn(B, rt["layout"].dim, device=dev)
    return S, f, a, a_prev, xi


def _sim_reward(terms, motion, S, f, a, a_prev, xi):
    r_terms = meval.eval_terms(terms.rewards, S, motion, f, a=a, a_prev=a_prev, xi=xi)
    return meval.aggregate_reward(r_terms, terms.reward_weights)


def _imag_reward(mdp, S, f, a, a_prev, xi):
    return mdp.reward(S, f, a, a_prev, w_contact=0.0)


def test_unknown_key_raises_with_allowed_list(runtime):
    with pytest.raises(KeyError) as ei:
        apply_term_overrides(runtime["terms"], runtime["mdp"], {"track": 0.5})
    msg = str(ei.value)
    assert "track" in msg
    for k in ("action_rate", "body_pos_std", "term_height"):
        assert k in msg  # the allowed list is surfaced


def test_empty_overrides_is_noop(runtime):
    terms, mdp = runtime["terms"], runtime["mdp"]
    cfg_before = terms.cfg
    apply_term_overrides(terms, mdp, {})
    assert terms.cfg is cfg_before  # untouched


def test_override_body_pos_std_dual_state_and_changed(runtime):
    terms, mdp, motion = runtime["terms"], runtime["mdp"], runtime["motion"]
    S, f, a, a_prev, xi = _inputs(runtime, seed=0)

    r_sim_before = _sim_reward(terms, motion, S, f, a, a_prev, xi)
    r_imag_before = _imag_reward(mdp, S, f, a, a_prev, xi)
    assert_close_fp32(r_sim_before, r_imag_before)  # baseline dual-state

    apply_term_overrides(terms, mdp, {"body_pos_std": 0.9})

    # both paths moved by the same override
    r_sim_after = _sim_reward(terms, motion, S, f, a, a_prev, xi)
    r_imag_after = _imag_reward(mdp, S, f, a, a_prev, xi)
    assert_close_fp32(r_sim_after, r_imag_after)  # dual-state preserved
    assert not torch.allclose(r_sim_before, r_sim_after), "override must change the reward"
    # the override actually landed on the cfg objects on both sides
    assert terms.cfg.body_pos_std == 0.9
    assert mdp.cfg.body_pos_std == 0.9
    # term cfg params were re-pointed to the rebuilt cfg
    assert terms.rewards["track"].params["cfg"] is terms.cfg


def test_override_action_rate_weight(runtime):
    terms, mdp, motion = runtime["terms"], runtime["mdp"], runtime["motion"]
    S, f, a, a_prev, xi = _inputs(runtime, seed=1)

    apply_term_overrides(terms, mdp, {"action_rate": -0.5})
    r_sim = _sim_reward(terms, motion, S, f, a, a_prev, xi)
    r_imag = _imag_reward(mdp, S, f, a, a_prev, xi)
    assert_close_fp32(r_sim, r_imag)
    # alias 'action_rate' resolved to field w_action_rate on both sides
    assert terms.cfg.w_action_rate == -0.5
    assert mdp.cfg.w_action_rate == -0.5
    # reward_weights folds CONTROL_DT into the penalty
    from mimicore.motion import CONTROL_DT
    assert terms.reward_weights["action_rate"] == pytest.approx(-0.5 * CONTROL_DT)


def test_override_soft_limit_factor_refreshes_cached_bounds(runtime):
    terms, mdp, motion = runtime["terms"], runtime["mdp"], runtime["motion"]
    S, f, a, a_prev, xi = _inputs(runtime, seed=2)

    r_before = _imag_reward(mdp, S, f, a, a_prev, xi)
    apply_term_overrides(terms, mdp, {"soft_limit_factor": 0.5})
    r_sim = _sim_reward(terms, motion, S, f, a, a_prev, xi)
    r_imag = _imag_reward(mdp, S, f, a, a_prev, xi)
    assert_close_fp32(r_sim, r_imag)  # cached mdp.soft_lo/hi were refreshed
    assert terms.cfg.soft_limit_factor == 0.5
    assert mdp.cfg.soft_limit_factor == 0.5
    # recompute expected bound to confirm mdp cache was refreshed, not stale
    kin = mdp.kin
    mid, half = (kin.q_lo + kin.q_hi) / 2, (kin.q_hi - kin.q_lo) / 2
    expected_lo = mid - half * 0.5
    assert torch.allclose(mdp.soft_lo, expected_lo)


def test_override_term_height_reaches_both_tcfgs(runtime):
    """TR-5.2: a termination override reaches mdp.tcfg + terms.tcfg; dual-state holds."""
    terms, mdp, motion = runtime["terms"], runtime["mdp"], runtime["motion"]
    S, f, a, a_prev, xi = _inputs(runtime, seed=3)

    # baseline dual-state agreement on the hard termination
    sim_term = meval.eval_terms(terms.terminations, S, motion, f, a=a, a_prev=a_prev, xi=xi)["bad_pose"]
    assert torch.equal(sim_term, mdp.termination(S, f))

    apply_term_overrides(terms, mdp, {"term_height": 0.05, "term_tilt": 0.5})

    # landed on tcfg on BOTH paths (the extracted component)
    assert terms.tcfg.term_height == 0.05
    assert mdp.tcfg.term_height == 0.05
    assert terms.tcfg.term_tilt == 0.5
    assert mdp.tcfg.term_tilt == 0.5
    # a termination override must NOT touch the reward cfg (clean component split)
    assert not hasattr(terms.cfg, "term_height")
    assert not hasattr(mdp.cfg, "term_tilt")
    # dual-state still agrees after the override
    sim_term_after = meval.eval_terms(terms.terminations, S, motion, f, a=a, a_prev=a_prev, xi=xi)["bad_pose"]
    assert torch.equal(sim_term_after, mdp.termination(S, f))
    # termination term params re-pointed to the rebuilt tcfg
    assert terms.terminations["bad_pose"].params["tcfg"] is terms.tcfg
    assert terms.terminations["soft"].params["tcfg"] is terms.tcfg


def test_allowed_keys_cover_reward_and_termination_fields():
    # every field on RewardCfg (.cfg) and TerminationsCfg (.tcfg) is addressable
    # (directly or via alias); 'track' excluded.
    from tasks.tracking.config.g1.env_cfg import TerminationsCfg
    from tasks.tracking.mdp.rewards import RewardCfg
    cfg_fields = {f.name for f in dataclasses.fields(RewardCfg)}
    tcfg_fields = {f.name for f in dataclasses.fields(TerminationsCfg)}
    resolved = {field for (_target, field) in ALLOWED_KEYS.values()}
    assert cfg_fields <= resolved
    assert tcfg_fields <= resolved

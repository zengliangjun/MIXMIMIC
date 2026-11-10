"""Dual-state duality gate (Phase 0): extracted terms reproduce instantTrack's MDP bit-for-bit.

Given identical ``(S, motion, f, a, a_prev, xi)``, the outputs of
``mimicore.mdp_eval.eval_terms`` over the tracking task's term definitions must
equal ``instanttrack.mdp.MDP``'s methods exactly. This is the contract that lets
the same evaluator label simulator transitions and imagined rollouts.
"""

from __future__ import annotations

import dataclasses
import types

import torch

import instanttrack.mdp as ref_mdp
import mimicore.kinematics as new_kin
import mimicore.mdp_eval as meval
import mimicore.motion as new_motion
import mimicore.robot as new_robot
import mimicore.rotations as rot
from instanttrack.g1.g1_constants import SPEC as REF_SPEC
from tasks.tracking.config.g1.env_cfg import TerminationsCfg
from tasks.tracking.mdp import observations as O
from tasks.tracking.mdp import rewards as R
from tasks.tracking.mdp import terminations as T

dev = "cuda" if torch.cuda.is_available() else "cpu"

assert_close = lambda x, y: torch.testing.assert_close(x, y, rtol=0.0, atol=0.0)  # noqa: E731
# Per docs/02_module_spec.md §7.1: TOL["fp32"] = 2e-5 covers algebraically-equal
# values that differ only in fp32 summation/multiplication order. Used for the
# reward *aggregate* (track×dt folded into weights vs oracle's (sum)×dt); every
# individual term dict entry is still compared bit-exact above.
assert_close_fp32 = lambda x, y: torch.testing.assert_close(x, y, rtol=2e-5, atol=2e-5)  # noqa: E731

# A mimicore RobotSpec whose fields are byte-identical to the instantTrack G1 spec.
NEW_SPEC = new_robot.RobotSpec(
    **{f.name: getattr(REF_SPEC, f.name) for f in dataclasses.fields(REF_SPEC)}
)


class _Term(types.SimpleNamespace):
    """Lightweight term cfg exposing .func / .params (what eval_terms reads)."""


def _rand_state(B, J):
    q = torch.randn(B, 4, device=dev, dtype=torch.float32)
    q = q / q.norm(dim=-1, keepdim=True)
    R = rot.quat_to_mat(q)
    return (
        torch.randn(B, 3, device=dev), R, torch.randn(B, 3, device=dev),
        torch.randn(B, 3, device=dev), torch.randn(B, J, device=dev),
        torch.randn(B, J, device=dev),
    )


def _build_oracle(kin, motion, default_q, xi_dim):
    return ref_mdp.MDP(kin, motion, default_q, xi_dim)  # defaults: SensingCfg(), RewardCfg()


def test_reward_terms_duality():
    kin = new_kin.Kinematics(NEW_SPEC, dev)
    motion = new_motion.ReferenceMotion.from_dir(NEW_SPEC.motion_dir, NEW_SPEC, kin, dev)
    J = NEW_SPEC.num_joints
    default_q = torch.tensor(NEW_SPEC.default_joint_pos_list(), device=dev, dtype=torch.float32)
    xi_dim = 1 + J + 3  # friction(1) + joint_offset(J) + com(3) — matches the default XiLayout
    cfg = R.RewardCfg()  # defaults == instantTrack RewardCfg defaults
    oracle = _build_oracle(kin, motion, default_q, xi_dim)

    reward_terms = {
        "track": _Term(func=R.track, params={"kin": kin, "cfg": cfg}),
        "e_body_pos": _Term(func=R.e_body_pos, params={"kin": kin}),
        "e_body_ori": _Term(func=R.e_body_ori, params={"kin": kin}),
        "e_root_pos": _Term(func=R.e_root_pos, params={"kin": kin}),
        "action_rate": _Term(func=R.action_rate, params={}),
        "joint_limit": _Term(func=R.joint_limit, params={"kin": kin, "cfg": cfg}),
    }

    torch.manual_seed(0)
    B = 8
    S = _rand_state(B, J)
    f = torch.randint(0, motion.num_frames, (B,), device=dev)
    a = torch.randn(B, J, device=dev)
    a_prev = torch.randn(B, J, device=dev)
    xi = torch.randn(B, xi_dim, device=dev)

    r_oracle, terms_oracle = oracle.reward(S, f, a, a_prev, terms=True)
    terms_new = meval.eval_terms(reward_terms, S, motion, f, a=a, a_prev=a_prev, xi=xi)
    assert set(terms_new.keys()) == set(terms_oracle.keys())
    for k in terms_oracle:
        assert_close(terms_new[k], terms_oracle[k])
    r_new = meval.aggregate_reward(terms_new, R.reward_weights(cfg))
    assert_close_fp32(r_new, r_oracle)


def test_termination_terms_duality():
    kin = new_kin.Kinematics(NEW_SPEC, dev)
    motion = new_motion.ReferenceMotion.from_dir(NEW_SPEC.motion_dir, NEW_SPEC, kin, dev)
    J = NEW_SPEC.num_joints
    default_q = torch.tensor(NEW_SPEC.default_joint_pos_list(), device=dev, dtype=torch.float32)
    tcfg = TerminationsCfg()  # defaults (0.25 / 0.8) == instantTrack ref thresholds
    oracle = _build_oracle(kin, motion, default_q, xi_dim=33)
    term_terms = {
        "bad_pose": _Term(func=T.bad_pose, params={"tcfg": tcfg}),
        "soft": _Term(func=T.soft, params={"tcfg": tcfg}),
    }
    torch.manual_seed(1)
    B = 8
    S = _rand_state(B, J)
    f = torch.randint(0, motion.num_frames, (B,), device=dev)
    a = torch.randn(B, J, device=dev)
    a_prev = torch.randn(B, J, device=dev)
    xi = torch.randn(B, 33, device=dev)
    out = meval.eval_terms(term_terms, S, motion, f, a=a, a_prev=a_prev, xi=xi)
    assert_close(out["bad_pose"], oracle.termination(S, f))
    assert_close(out["soft"], oracle.soft_termination(S, f))


def test_obs_and_critic_duality():
    kin = new_kin.Kinematics(NEW_SPEC, dev)
    motion = new_motion.ReferenceMotion.from_dir(NEW_SPEC.motion_dir, NEW_SPEC, kin, dev)
    J = NEW_SPEC.num_joints
    default_q = torch.tensor(NEW_SPEC.default_joint_pos_list(), device=dev, dtype=torch.float32)
    xi_dim = 1 + J + 3
    oracle = _build_oracle(kin, motion, default_q, xi_dim)
    obs_terms = {
        "joint_pos_rel": _Term(func=O.joint_pos_rel, params={"default_q": default_q}),
        "joint_vel": _Term(func=O.joint_vel, params={}),
        "ang_vel_body": _Term(func=O.ang_vel_body, params={}),
        "gravity_body": _Term(func=O.gravity_body, params={}),
        "prev_action": _Term(func=O.prev_action, params={}),
        "root_ori_6d": _Term(func=O.root_ori_6d, params={}),
    }
    torch.manual_seed(2)
    B = 8
    S = _rand_state(B, J)
    f = torch.randint(0, motion.num_frames, (B,), device=dev)
    a_prev = torch.randn(B, J, device=dev)
    xi = torch.randn(B, xi_dim, device=dev)

    out = meval.eval_terms(obs_terms, S, motion, f, a=a_prev, a_prev=a_prev, xi=xi)
    assert_close(O.assemble_obs(out), oracle.obs(S, a_prev, xi, f))

    critic_terms = {"critic": _Term(func=O.critic_features, params={"kin": kin})}
    a = torch.randn(B, J, device=dev)
    c_new = meval.eval_terms(critic_terms, S, motion, f, a=a, a_prev=a_prev, xi=xi)["critic"]
    assert_close(c_new, oracle.critic_features(S, f, xi))


def test_eval_terms_pure_isomorphism():
    """The dual-state contract: same S in -> same output (sim state and imagined
    state are fed through the identical pure function)."""
    kin = new_kin.Kinematics(NEW_SPEC, dev)
    motion = new_motion.ReferenceMotion.from_dir(NEW_SPEC.motion_dir, NEW_SPEC, kin, dev)
    J = NEW_SPEC.num_joints
    cfg = R.RewardCfg()
    terms = {"track": _Term(func=R.track, params={"kin": kin, "cfg": cfg})}
    torch.manual_seed(3)
    S = _rand_state(4, J)
    f = torch.randint(0, motion.num_frames, (4,), device=dev)
    a = torch.randn(4, J, device=dev)
    a_prev = torch.randn(4, J, device=dev)
    xi = torch.randn(4, 1 + J + 3, device=dev)
    out_a = meval.eval_terms(terms, S, motion, f, a=a, a_prev=a_prev, xi=xi)
    # identical call -> identical output (no hidden state dependence)
    out_b = meval.eval_terms(terms, S, motion, f, a=a, a_prev=a_prev, xi=xi)
    assert_close(out_a["track"], out_b["track"])


def test_mdp_holder_equivalence_and_contact():
    """Phase 5 (A1): the migrated MDP holder reproduces instantTrack MDP bit-for-bit,
    including the opt-in contact reward branch (AC-3 / AC-5)."""
    from tasks.tracking.mdp.mdp import MDP as NewMDP
    from tasks.tracking.mdp.rewards import RewardCfg

    kin = new_kin.Kinematics(NEW_SPEC, dev)
    motion = new_motion.ReferenceMotion.from_dir(NEW_SPEC.motion_dir, NEW_SPEC, kin, dev)
    J = NEW_SPEC.num_joints
    default_q = torch.tensor(NEW_SPEC.default_joint_pos_list(), device=dev, dtype=torch.float32)
    xi_dim = 1 + J + 3
    sensing = NEW_SPEC.sensing
    oracle = ref_mdp.MDP(kin, motion, default_q, xi_dim, sensing=sensing)
    new_mdp = NewMDP(kin, motion, default_q, xi_dim, sensing=sensing, cfg=RewardCfg())

    FEET = [NEW_SPEC.tracked_bodies.index(b) for b in ("left_ankle_roll_link", "right_ankle_roll_link")]
    oracle.feet = FEET
    new_mdp.feet = FEET

    torch.manual_seed(4)
    B = 8
    S = _rand_state(B, J)
    f = torch.randint(0, motion.num_frames, (B,), device=dev)
    a = torch.randn(B, J, device=dev)
    a_prev = torch.randn(B, J, device=dev)
    xi = torch.randn(B, xi_dim, device=dev)

    # obs / critic_features / soft_termination: bit-exact
    assert_close(new_mdp.obs(S, a_prev, xi, f), oracle.obs(S, a_prev, xi, f))
    assert_close(new_mdp.critic_features(S, f, xi), oracle.critic_features(S, f, xi))
    assert_close(new_mdp.soft_termination(S, f), oracle.soft_termination(S, f))
    assert_close(new_mdp.termination(S, f), oracle.termination(S, f))

    # add_noise: bit-exact with synced RNG
    torch.manual_seed(5)
    o_n = new_mdp.add_noise(new_mdp.obs(S, a_prev, xi, f))
    torch.manual_seed(5)
    o_o = oracle.add_noise(oracle.obs(S, a_prev, xi, f))
    assert_close(o_n, o_o)

    # reward without contact: fp32-equal to the oracle (dual-state aggregate)
    assert_close_fp32(new_mdp.reward(S, f, a, a_prev, w_contact=0.0),
                      oracle.reward(S, f, a, a_prev, w_contact=0.0))

    # reward with contact: fp32-equal to the oracle AND differs from w_contact=0
    r_c = new_mdp.reward(S, f, a, a_prev, w_contact=0.25)
    r_0 = new_mdp.reward(S, f, a, a_prev, w_contact=0.0)
    assert_close_fp32(r_c, oracle.reward(S, f, a, a_prev, w_contact=0.25))
    assert not torch.allclose(r_c, r_0), "w_contact>0 must change the reward"

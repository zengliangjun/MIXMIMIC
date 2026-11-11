"""Phase 10 T5 / AC-3: residual_action ≡ existing ``pi_ref_skip`` flag.

With ``pi_ref_skip`` the deterministic policy adds the reference joint-position
quotient to its raw action: ``a = dec(...) + (q_ref - ref_q0) / ref_alpha``, where
``q_ref`` is read from the goal at ``GOAL_Q_OFFSET`` (nets.py L184-186). This was
already wired in a prior phase; T5 only flips the flag on for nablamimic (T7).

  * TR-5.2: forward test asserts the exact offset is added when ``ref_skip`` is set
    and absent when it is None; ``policy_ref_skip_cfg`` targets GOAL_Q_OFFSET with
    lengths matching the robot's joint count.
"""

from __future__ import annotations

import dataclasses

import torch

import mimicore.robot as new_robot
from instanttrack.g1.g1_constants import SPEC as REF_SPEC
from mimicore.motion import GOAL_Q_OFFSET
from tasks.tracking.rl.nets import Policy, policy_ref_skip_cfg

NEW_SPEC = new_robot.RobotSpec(
    **{f.name: getattr(REF_SPEC, f.name) for f in dataclasses.fields(REF_SPEC)}
)


def test_pi_ref_skip_adds_reference_quotient_offset():
    act_dim = 3
    ref_off, ref_q0, ref_alpha = 2, [0.1, 0.2, 0.3], [1.0, 2.0, 0.5]
    torch.manual_seed(0)
    p = Policy(obs_dim=2, goal_dim=8, act_dim=act_dim, hist=2, z_dim=4,
               enc_hidden=(8,), dec_hidden=(8,),
               ref_skip=(ref_off, ref_q0, ref_alpha))
    p.eval()

    obs_hist = torch.randn(1, 2, 2)
    goal = torch.randn(1, 8)
    q_ref = torch.tensor([[0.5, -0.5, 1.0]])
    goal[..., ref_off:ref_off + act_dim] = q_ref

    with torch.no_grad():
        out_skip = p(obs_hist, goal)
        saved = p.ref_off
        p.ref_off = None            # disable the residual branch
        out_base = p(obs_hist, goal)
        p.ref_off = saved           # restore

    expected = (q_ref - torch.tensor(ref_q0)) / torch.tensor(ref_alpha)
    assert torch.allclose(out_skip - out_base, expected, atol=1e-6)
    # the offset must actually move the action for a nonzero q_ref - ref_q0
    assert not torch.allclose(out_skip, out_base)


def test_pi_ref_skip_none_leaves_action_unchanged():
    torch.manual_seed(1)
    p = Policy(obs_dim=2, goal_dim=8, act_dim=3, hist=2, z_dim=4,
               enc_hidden=(8,), dec_hidden=(8,), ref_skip=None)
    assert p.ref_off is None
    obs_hist = torch.randn(1, 2, 2)
    goal = torch.randn(1, 8)
    with torch.no_grad():
        out = p(obs_hist, goal)
    # shape sanity: no offset branch → output is the raw decoder action
    assert out.shape == (1, 3)


def test_policy_ref_skip_cfg_targets_goal_q_offset():
    ref_off, ref_q0, ref_alpha = policy_ref_skip_cfg(NEW_SPEC)
    assert ref_off == GOAL_Q_OFFSET
    J = NEW_SPEC.num_joints
    assert len(ref_q0) == J
    assert len(ref_alpha) == J
    # default joint positions and action scales come from the robot spec
    assert ref_q0 == NEW_SPEC.default_joint_pos_list()
    assert ref_alpha == NEW_SPEC.action_scale_list()

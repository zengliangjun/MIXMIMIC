"""Velocity MDP stubs must keep the tracking tensor contract.

The imagined rollout feeds ``(B, Hh, ...)`` state stacks to ``obs`` and sizes the
critic as ``inv_dim + critic_extra + goal``; an all-zero 2-D stub used to break
both (hist slicing and a 116 vs 187 critic mismatch).
"""

from __future__ import annotations

import torch

from mimicenv.dr import XiLayout
from mimicenv.robots import get_robot
from mimicore.kinematics import Kinematics
from mimicore.state import inv_dim
from tasks.velocity.runtime import VelocityMDP


def _stack(shape, grad: bool = False) -> torch.Tensor:
    return torch.zeros(shape, requires_grad=grad)


def test_obs_and_critic_features_follow_tracking_shapes():
    spec = get_robot("g1")
    kin = Kinematics(spec, "cpu")
    layout = XiLayout(spec, "cpu")
    mdp = VelocityMDP(spec, kin, layout, "cpu", obs_dim=8, hist=4)

    B, H, J = 2, 4, spec.num_joints
    S = (_stack((B, H, 3), True), _stack((B, H, 3, 3)), _stack((B, H, 3)), _stack((B, H, 3)),
         _stack((B, H, J)), _stack((B, H, J)))
    f = torch.zeros(B, H, dtype=torch.long)

    # replay-buffer history stack -> (B, Hh, obs_dim) for policy/imagined rollout
    o_hist = mdp.obs(S, None, None, f)
    assert o_hist.shape == (B, H, 8)
    # single-frame state -> (B, obs_dim), appended as one history frame per imag step
    S1 = tuple(t[:, -1] for t in S)
    assert mdp.obs(S1, None, None, f[:, -1]).shape == (B, 8)

    # critic input stays differentiable through the imagined state (v_boot path)
    X = mdp.critic_features(S, None, None)
    assert X.shape == (B, H, inv_dim(J) + mdp.critic_extra)
    assert X.requires_grad

    # runner width: inv_dim + critic_extra + VelocityMotion.goal_dim(K)=3
    assert X.shape[-1] + 3 == 187

"""The State 6-tuple and its pure, robot-agnostic transforms (L1).

State tuple ``S = (p, R, v, w, q, qd)``: root position, rotation matrix, world
linear/angular velocity of the root link frame, joint positions and velocities.
``J`` (number of joints) is always derived from the tensors or passed explicitly;
it is never hardcoded, so the same code serves every robot.

Moved from instantTrack ``mdp.py`` (the module-level pure functions). The stateful
:class:`instanttrack.mdp.MDP` heads (reward / termination / observation / critic
features) stay in the task layer and consume these primitives.
"""

from __future__ import annotations

import torch

from mimicore.rotations import (
    mat_to_6d,
    mat_to_quat,
    mm3,
    mv3,
    quat_to_mat,
    yaw_mat,
)


def state_dim(J: int) -> int:
    return 3 + 4 + 3 + 3 + J + J


def obs_dim(J: int) -> int:
    return J + J + 3 + 3 + J + 6


def obs_scale(J: int) -> torch.Tensor:
    # normalization of the obs before the policy (qd and angular velocity are large)
    return torch.cat(
        (torch.ones(J), torch.full((J,), 0.1), torch.full((3,), 0.25), torch.ones(3), torch.ones(J), torch.ones(6))
    )


def flatten_state(S) -> torch.Tensor:
    p, R, v, w, q, qd = S
    return torch.cat((p, mat_to_quat(R), v, w, q, qd), -1)


def unflatten_state(x: torch.Tensor):
    J = (x.shape[-1] - 13) // 2
    return x[..., 0:3], quat_to_mat(x[..., 3:7]), x[..., 7:10], x[..., 10:13], x[..., 13 : 13 + J], x[..., 13 + J :]


def invariant_features(S) -> torch.Tensor:
    """Heading- and position-invariant state features: height, tilt (6D), body-frame velocities, joints."""
    p, R, v, w, q, qd = S
    H = yaw_mat(R)
    Rt = R.transpose(-1, -2)
    return torch.cat(
        (
            p[..., 2:3],
            mat_to_6d(mm3(H.transpose(-1, -2), R)),
            mv3(Rt, v),
            mv3(Rt, w),
            q,
            qd,
        ),
        -1,
    )


def inv_dim(J: int) -> int:
    return 1 + 6 + 3 + 3 + J + J

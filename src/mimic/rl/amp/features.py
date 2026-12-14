"""AMP style features: anchor-relative state of a subset of tracked bodies.

Ported from ``supermimic.amp.features`` (same layout and math). Each body
contributes 15 numbers — anchor-relative position (3), the first two columns of
the anchor-relative rotation matrix (6), and body-frame linear / angular
velocities (3 + 3). The discriminator consumes two consecutive feature vectors
(390 for 13 bodies), so a feature is a deterministic function of the state
alone.

Unlike the reference, which reads the simulator's ``world_frame_bodies``, this
port runs the MIXMIMIC differentiable FK (:class:`mimicore.kinematics.Kinematics`)
so the same extractor serves the imagined rollout, the replay buffer and the
expert clips.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

FEATURES_PER_BODY = 15
"""3 relative position + 6 relative rotation + 3 linear + 3 angular."""


def feature_dim(num_bodies: int) -> int:
    """Width of one AMP feature vector for ``num_bodies`` tracked bodies."""
    return num_bodies * FEATURES_PER_BODY


def resolve_body_indexes(
    body_names: Sequence[str],
    amp_body_names: Sequence[str],
    anchor_name: str,
) -> tuple[torch.Tensor, int]:
    """Locate the AMP body subset and its anchor in ``body_names``."""
    missing = [name for name in (*amp_body_names, anchor_name) if name not in body_names]
    if missing:
        raise ValueError(
            f"AMP bodies not tracked by the motion command: {missing}; "
            f"available bodies: {list(body_names)}"
        )
    return (
        torch.tensor([body_names.index(name) for name in amp_body_names], dtype=torch.long),
        body_names.index(anchor_name),
    )


def to_body_frame(rot_mat: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
    """Rotate world-frame vectors into each body's frame: ``R^T v``."""
    return (rot_mat.transpose(-1, -2) @ vec.unsqueeze(-1)).squeeze(-1)


def body_features(
    pos: torch.Tensor,
    rot_mat: torch.Tensor,
    lin_vel: torch.Tensor,
    ang_vel: torch.Tensor,
    body_indexes: torch.Tensor,
    anchor_index: int,
) -> torch.Tensor:
    """Build ``(..., len(body_indexes) * 15)`` AMP features from world-frame bodies.

    ``pos`` / ``rot_mat`` / ``lin_vel`` / ``ang_vel`` are the kinematics outputs
    (``(..., num_bodies, *)`` with ``rot_mat`` a rotation matrix). The result is
    ordered body-major, the four groups concatenated within each body, matching
    the reference layout.
    """
    anchor_pos = pos[..., anchor_index : anchor_index + 1, :]
    anchor_rot = rot_mat[..., anchor_index : anchor_index + 1, :, :]
    body_pos = pos[..., body_indexes, :]
    body_rot = rot_mat[..., body_indexes, :, :]

    rel_pos = to_body_frame(anchor_rot, body_pos - anchor_pos)
    rel_rot = anchor_rot.transpose(-1, -2) @ body_rot
    rel_vel = to_body_frame(body_rot, lin_vel[..., body_indexes, :])
    rel_ang_vel = to_body_frame(body_rot, ang_vel[..., body_indexes, :])

    lead = pos.shape[:-2]
    num = body_indexes.numel()
    return torch.cat(
        (
            rel_pos.reshape(*lead, num * 3),
            rel_rot[..., :, :2].reshape(*lead, num * 6),
            rel_vel.reshape(*lead, num * 3),
            rel_ang_vel.reshape(*lead, num * 3),
        ),
        dim=-1,
    )


class AmpFeatureExtractor:
    """AMP features for one tracked-body ordering, with the subset resolved once."""

    def __init__(
        self,
        kin,
        tracked_body_names: Sequence[str],
        amp_body_names: Sequence[str],
        anchor_name: str,
        device: str | torch.device | None = None,
    ) -> None:
        body_indexes, self.anchor_index = resolve_body_indexes(
            tracked_body_names, amp_body_names, anchor_name
        )
        # Keep the index tensor on the compute device: indexing a CUDA tensor with
        # a CPU index forces an implicit host sync.
        self.body_indexes = body_indexes.to(device) if device is not None else body_indexes
        self.kin = kin
        self.dim = feature_dim(len(amp_body_names))

    def __call__(
        self,
        pos: torch.Tensor,
        rot_mat: torch.Tensor,
        lin_vel: torch.Tensor,
        ang_vel: torch.Tensor,
    ) -> torch.Tensor:
        return body_features(
            pos, rot_mat, lin_vel, ang_vel, self.body_indexes, self.anchor_index
        )

    def from_state(self, S) -> torch.Tensor:
        """Features of one world-model state ``(p, R, v, w, q, qd)``.

        Leading dimensions (e.g. ``(B, H)``) are preserved; the FK is restricted
        to the tracked bodies, which is exactly the ordering this extractor was
        resolved against.
        """
        p, R, v, w, q, qd = S
        pos, rot, lin, ang = self.kin.forward(p, R, v, w, q, qd, all_bodies=False)
        return self(pos, rot, lin, ang)

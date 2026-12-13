"""Structural robot description consumed by the pure motion and FK layers."""

from __future__ import annotations

from typing import Callable, Protocol

import numpy as np

# (root position (T,3), root quaternion wxyz (T,4), joint positions (T,J), fps)
MotionArrays = tuple[np.ndarray, np.ndarray, np.ndarray, float]


class RobotModel(Protocol):
    """The robot fields needed below the concrete environment package."""

    mjcf_path: str
    joint_names: tuple[str, ...]
    tracked_bodies: tuple[str, ...]
    motion_glob: str
    load_motion: Callable[[str], MotionArrays]

    @property
    def num_joints(self) -> int: ...

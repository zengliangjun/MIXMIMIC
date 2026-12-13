"""G1 binding between the tracking task and the standalone env runtime."""

from __future__ import annotations

from mimicenv.robot import RobotSpec
from mimicenv.robots import get_robot


def g1_spec() -> RobotSpec:
    """Resolve the G1 entity through the environment-owned robot registry."""
    return get_robot("g1")


def build_g1_runtime(device: str, default_q=None, motion_dir: str | None = None,
                     env_cfg=None, hist: int | None = None):
    """Build the generic tracking runtime with the registered G1 entity."""
    from mimicenv.config.runtime import build_runtime

    return build_runtime(g1_spec(), device, default_q=default_q, motion_dir=motion_dir,
                         env_cfg=env_cfg, hist=hist)

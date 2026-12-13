"""Unitree G1 robot entity registration."""

from __future__ import annotations

import dataclasses

from mimicenv.robot import RobotSpec
from mimicenv.robots import register_robot
from mimicenv.robots.g1.spec import SPEC


def make_spec() -> RobotSpec:
    """Return a fresh immutable copy so env-specific sensing changes stay local."""
    return RobotSpec(**{f.name: getattr(SPEC, f.name) for f in dataclasses.fields(SPEC)})


register_robot("g1", make_spec)

__all__ = ["SPEC", "make_spec"]

"""G1-specific layer: pin the Unitree G1 robot spec and wrap the generic runtime.

This is the only module under ``tasks.tracking.config`` that binds to G1. It owns
:func:`g1_spec` (the G1 :class:`RobotSpec`, cloned field-for-field from
``tasks.tracking.config.robots.g1.assets.g1_spec.SPEC``) and the thin
:func:`build_g1_runtime` wrapper that injects the G1 spec into the generic
:func:`tasks.tracking.config.runtime.build_runtime`.

Everything else (term set, declarative env config, motion config, runtime
assembly, term overrides) is robot-agnostic and lives at
``tasks.tracking.config`` root.
"""

from __future__ import annotations

import dataclasses

from mimicore.robot import RobotSpec


def g1_spec() -> RobotSpec:
    """The G1 :class:`RobotSpec`, cloned field-for-field from the MIXMIMIC SPEC (R7)."""
    from tasks.tracking.config.robots.g1.assets.g1_spec import SPEC as _SPEC

    return RobotSpec(**{f.name: getattr(_SPEC, f.name) for f in dataclasses.fields(_SPEC)})


def build_g1_runtime(device: str, default_q=None, motion_dir: str | None = None,
                     env_cfg=None, hist: int | None = None):
    """G1 convenience wrapper: build a runtime from :func:`g1_spec`.

    Signature matches the generic :func:`tasks.tracking.config.runtime.build_runtime`
    minus the leading ``spec`` (which is supplied here from :func:`g1_spec`).
    """
    from tasks.tracking.config.runtime import build_runtime

    return build_runtime(g1_spec(), device, default_q=default_q, motion_dir=motion_dir,
                         env_cfg=env_cfg, hist=hist)

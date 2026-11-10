"""Shared G1 robot config (Phase 8, config #1).

All in-scope algorithms (supermimic / instanttrack / blinkmimic) target the same
G1 robot, so a single shared :class:`G1RobotCfg` lives at the ``robots/g1/``
parent level rather than being duplicated in each algorithm subdir.

Currently it carries only the robot identity; the numeric robot spec still comes
from ``g1_spec.SPEC`` (reused lazily). Multi-robot abstraction (``robots/h1/``
etc.) is deferred until a second robot lands — no premature base class.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class G1RobotCfg:
    """G1 robot identity config (shared across algorithms)."""

    robot: str = "g1"

    @property
    def spec(self):
        """Lazily resolve the G1 :class:`RobotSpec` (needs the G1 data dir).

        Imported inside the property so this module stays importable without the
        G1 data dir resolved (Phase 7 lesson: no top-level import of the spec).
        """
        from tasks.tracking.config.g1.g1_spec import SPEC

        return SPEC

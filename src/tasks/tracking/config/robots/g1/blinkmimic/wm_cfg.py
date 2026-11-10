"""blinkmimic world-model config (Phase 8, config #3).

blinkmimic inherits instantTrack's WM config verbatim —
``scripts/presets.sh [main]`` carries no further WM diff vs. [instanttrack]
(the frozen baseline fixture shows identical ``wm_hidden`` / ``wm_structured``
/ ``wm_mirror``). So this subclass adds no overrides; it exists to give
blinkmimic a discoverable config class and a landing spot for a future diff.
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.instanttrack.wm_cfg import InstantTrackWMCfg


@dataclass
class BlinkMimicWMCfg(InstantTrackWMCfg):
    """blinkmimic WM config = inherits instantTrack (no further WM diff)."""

"""instantTrack world-model config (Phase 8, config #3).

Overrides vs. :class:`BaseWMCfg` copied verbatim from
``tasks.tracking.config.g1.presets._INSTANTTRACK_CORE`` (presets.py L28-L63):
a wider-but-shallower ``wm_hidden``, a structured latent, and a 0.5 batch
mirror share. All other WM fields keep the SuperMimic base defaults.
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.base import BaseWMCfg


@dataclass
class InstantTrackWMCfg(BaseWMCfg):
    """instantTrack WM config (faithful to scripts/presets.sh [instanttrack])."""

    wm_hidden: tuple[int, ...] = (1024, 1024, 1024)
    wm_structured: bool = True
    wm_mirror: float = 0.5

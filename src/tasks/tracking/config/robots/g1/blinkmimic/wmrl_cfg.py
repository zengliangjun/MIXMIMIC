"""blinkmimic WM-side training config (Phase 8, config #5).

Inherits :class:`InstantTrackWMRLCfg`, then applies the ``_BLINKMIMIC_CORE``
overrides (presets.py L71-L79): a shorter ``iterations`` count, a faster
checkpoint cadence, ``eprobe_async=20``, and ``eprobe_active=0`` (eprobe
steering disabled — the source [main] omits it). These are copied verbatim from
the source flag string.
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.instanttrack.wmrl_cfg import (
    InstantTrackWMRLCfg,
)


@dataclass
class BlinkMimicWMRLCfg(InstantTrackWMRLCfg):
    """blinkmimic WMRL config (faithful to scripts/presets.sh [main])."""

    iterations: int = 3500
    ckpt_every: int = 100
    ckpt_minutes: float = 0.0
    eprobe_async: int = 20
    eprobe_active: int = 0

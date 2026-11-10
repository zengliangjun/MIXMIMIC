"""instantTrack WM-side training config (Phase 8, config #5).

Overrides vs. :class:`BaseWMRLCfg` copied verbatim from
``_INSTANTTRACK_CORE``: the shared base ``lr`` (4e-4), the muon WM optimizer,
the eprobe steering block, and the checkpoint cadence. Only fields that differ
from the SuperMimic base default are listed (e.g. ``ckpt_minutes`` stays at the
base default 3.0, so it is not re-declared here — it coincides with the source
value).
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.base import BaseWMRLCfg


@dataclass
class InstantTrackWMRLCfg(BaseWMRLCfg):
    """instantTrack WMRL config (faithful to scripts/presets.sh [instanttrack])."""

    lr: float = 4e-4
    wm_batches: int = 5
    wm_only_iters: int = 0
    wm_opt: str = "muon"
    # eprobe steering (share>0 arms the subsystem; checkpoint ctrl)
    eprobe_active: int = 372
    eprobe_share: float = 0.15
    eprobe_every: int = 125
    eprobe_start: int = 1000
    eprobe_decay: float = 0.7
    eprobe_graph: bool = True
    eprobe_async: int = 10
    # checkpoint cadence (algorithm defaults; per-run paths stay CLI-only)
    ckpt_every: int = 2000
    ckpt_light: bool = True

"""NablaMimic WM-side training config (Phase 9, config #5).

Applies the legacy ``_NABLAMIMIC_CORE`` overrides, copied verbatim:
* ``iterations=400_000`` (vs. base 320_000)
* the action-target recipe: ``act_cot_clip=3``, ``at_steps=8``, ``at_delta=0.03``

``lr`` / ``utd`` / ``wm_opt`` / ... stay at the base defaults — they coincide
with the legacy preset, verified bit-exact by the frozen baseline fixture (so no
override is needed, and adding one would be a drift risk).
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.base import BaseWMRLCfg


@dataclass
class NablaMimicWMRLCfg(BaseWMRLCfg):
    """NablaMimic WMRL config: longer training horizon + action-target recipe."""

    iterations: int = 400_000
    act_cot_clip: float | None = 3
    at_steps: int = 8
    at_delta: float = 0.03
    at_lr: float = 6e-4              # Phase 10 B2: --action-target-lr (faithful configs/base/ours.args)
    at_delta_floor: float = 0.3      # Phase 10 B2: --action-target-delta-floor (faithful ours.args)

"""SuperMimic world-model config (Phase 8, config #3).

All defaults — SuperMimic is the bit-exact paper baseline, so this subclass
carries no overrides vs. :class:`BaseWMCfg`. Kept as a distinct subclass (not
an alias of the base) so every algorithm has a discoverable, greppable config
class, and a future SuperMimic override lands in the obvious place.
"""
from __future__ import annotations

from dataclasses import dataclass

from tasks.tracking.config.robots.g1.base import BaseWMCfg


@dataclass
class SuperMimicWMCfg(BaseWMCfg):
    """SuperMimic WM config = base defaults (paper baseline)."""

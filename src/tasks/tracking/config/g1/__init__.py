"""Unitree G1 (29 DoF) tracking config: robot spec + runtime assembly + presets."""

from .motion_cfg import MotionCfg
from .presets import PRESETS, DEFERRED_FLAGS, get_preset, list_presets
from .term_overrides import apply_term_overrides
from .env_cfgs import build_g1_runtime, g1_spec

__all__ = [
    "g1_spec",
    "build_g1_runtime",
    "MotionCfg",
    "PRESETS",
    "DEFERRED_FLAGS",
    "get_preset",
    "list_presets",
    "apply_term_overrides",
]

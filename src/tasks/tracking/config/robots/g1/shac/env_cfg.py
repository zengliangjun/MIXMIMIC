"""shac env config entry-point (Phase 9, config #2).

shac does not override the env config vs. the other migrated algorithms (the
frozen baseline fixture shows an identical ``env_cfg`` block), so this factory
delegates to the shared :func:`make_default_env_cfg`.
"""
from __future__ import annotations

from tasks.tracking.config.g1.env_cfg import TrackingEnvCfg, make_default_env_cfg


def make_env_cfg() -> TrackingEnvCfg:
    """Return the shac env config (= current default behavior, bit-exact)."""
    return make_default_env_cfg()

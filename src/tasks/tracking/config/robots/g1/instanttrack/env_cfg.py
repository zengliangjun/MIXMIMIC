"""instantTrack env config entry-point (Phase 8, config #2).

instantTrack does not override the env config vs. SuperMimic (the frozen
baseline fixture shows an identical ``env_cfg`` block), so this factory
delegates to the shared :func:`make_default_env_cfg`. Kept per-algorithm for a
uniform entry-point shape and a clear landing spot for a future override.
"""
from __future__ import annotations

from tasks.tracking.config.g1.env_cfg import TrackingEnvCfg, make_default_env_cfg


def make_env_cfg() -> TrackingEnvCfg:
    """Return the instantTrack env config (= current default behavior)."""
    return make_default_env_cfg()

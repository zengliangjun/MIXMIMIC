"""NablaMimic env config entry-point (Phase 9, config #2).

Shares the default :class:`TrackingEnvCfg` with the other migrated algorithms —
none override rewards / terminations / observations / scene / ... (verified by
the frozen baseline fixture, where ``env_cfg`` is identical across algos). So
this factory delegates to the shared :func:`make_default_env_cfg`.

Kept per-algorithm (rather than pointing the entry-point directly at the shared
factory) so a future env_cfg override lands here and the registry entry-point
shape stays uniform across algorithms.
"""
from __future__ import annotations

from tasks.tracking.config.g1.env_cfg import TrackingEnvCfg, make_default_env_cfg


def make_env_cfg() -> TrackingEnvCfg:
    """Return the NablaMimic env config (= current default behavior, bit-exact)."""
    return make_default_env_cfg()

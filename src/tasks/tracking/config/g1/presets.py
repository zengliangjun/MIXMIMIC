"""Layer-4 algorithm presets for the G1 tracking task.

Each preset is an :class:`AlgorithmPreset` translating a project's flag string
into the layered config (see docs/03_migration_mapping.md §4).

**Phase 8/9 reorganization (config registry):** every algorithm
(``supermimic`` / ``instanttrack`` / ``blinkmimic`` / ``nablamimic`` / ``shac``)
lives as 5 per-algorithm config objects under
``tasks/tracking/config/robots/g1/<algo>/`` and is projected into an
``AlgorithmPreset`` on demand by
:func:`tasks.tracking.config.robots.g1.registry.assemble_algo`
(via :func:`tasks.tracking.config.robots.g1.adapter.project_to_preset`). The 5
configs are the single authoritative source; ``AlgorithmPreset`` degrades to a
compatibility projection, so the existing ``get_preset -> build_runner`` entry
works unchanged (runner zero-touch).

The legacy flat ``PRESETS`` dict is **retired** (empty) — no algorithm is
materialized there, so there is no dual source of truth (spec AC-5). Only
``xmimic`` remains un-migrated (it is not registered / not listed).

* ``supermimic`` — SuperMimic paper defaults; the bit-exact equivalence target.
* ``instanttrack`` / ``blinkmimic`` — 100% faithful to ``scripts/presets.sh``.
* ``nablamimic`` / ``shac`` — Phase 3 alignment presets, now in the registry
  (``exact_sim`` still deferred, needs ``nablaengine`` — see :data:`DEFERRED_FLAGS`).
"""

from __future__ import annotations

from mimic.config import AlgorithmPreset

# Legacy flat preset dict — RETIRED (Phase 9). All algorithms migrated to the
# per-algorithm config registry (see module docstring); keeping this empty
# (rather than removing the symbol) preserves the public API surface guarded by
# tests/test_api_coverage.py and avoids a dual source of truth. Nothing reads it.
PRESETS: dict[str, AlgorithmPreset] = {}

# Unported source-project flags per preset (for `--list-presets` display). The
# migrated PyTorch algos are 100% faithful (every scripts/presets.sh flag is now
# modeled by their per-algorithm configs), so their lists stay empty. Only
# nablamimic / shac still defer exact_sim (needs nablaengine) and other unported
# source systems.
DEFERRED_FLAGS: dict[str, list[str]] = {
    # migrated algos: every source flag is modeled → nothing deferred.
    "supermimic": [],
    "instanttrack": [],
    "blinkmimic": [],
    # Phase 3 NablaMimic alignment: landed = learned_wm placeholder dynamics +
    # perrow_clip_target ported math (clip + RMS target + 1-step regression).
    # Deferred = exact_sim (needs nablaengine) + unported source systems + full
    # PODS ring-buffer / cross-window M-step + curve alignment (spec §3.2 / Q2).
    "nablamimic": [
        "dynamics=exact_sim (needs nablaengine — not installed)",
        "critic_pre_state", "term_penalty", "anchor_to_decoder",
        "enc_hoist", "residual_action", "reset_sampling", "actor_ema",
        "PPO gradient", "PODS ring-buffer + cross-window M-step regression",
        "curve alignment",
    ],
    "shac": [
        "dynamics=exact_sim (needs nablaengine — not installed)",
        "critic_pre_state", "term_penalty", "anchor_to_decoder",
        "enc_hoist", "residual_action", "reset_sampling", "actor_ema",
        "PPO gradient", "curve alignment",
    ],
}


def _registry():
    """Lazy accessor for the per-algorithm config registry.

    Imported on demand (not at module top) to avoid any import-cycle risk: the
    algo subpackages import ``registry`` at import time, and ``registry``
    imports ``adapter`` (which lazily imports ``mimic.config``). presets sits
    downstream of all of them, so a top-level import would be safe today, but
    the lazy shape matches the dynamics / gradient registry pattern and stays
    robust to future reordering.
    """
    from tasks.tracking.config.robots.g1 import registry
    return registry


def get_preset(name: str) -> AlgorithmPreset:
    """Return a fresh AlgorithmPreset for ``name`` (a copy; callers may mutate).

    Every preset is projected from the 5-config registry via
    :func:`registry.assemble_algo` (the legacy flat ``PRESETS`` dict is retired).
    The returned object is always a fresh instance, so callers can layer
    overrides via ``with_overrides`` without touching the source configs.

    Raises ``KeyError`` for an unknown name, listing the registered presets.
    """
    reg = _registry()
    if name in reg.list_algos():
        return reg.assemble_algo(name)
    raise KeyError(f"unknown preset {name!r}; available: {reg.list_algos()}")


def list_presets() -> list[str]:
    """Sorted list of all registered (migrated) presets."""
    return sorted(_registry().list_algos())

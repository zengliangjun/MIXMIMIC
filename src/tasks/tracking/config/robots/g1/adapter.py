"""Adapter: project the 5 per-algorithm configs into an AlgorithmPreset (Phase 8).

``project_to_preset`` is the single projection point (5 configs -> flat preset).
The 5 configs are the authoritative source; ``AlgorithmPreset`` degrades to a
compatibility projection so the existing ``get_preset -> build_runner`` entry
works unchanged (runner zero-touch, spec Q1/Q2).

Projection rules (see the field-ownership table in spec.md):

* Every field of ``wm`` / ``envrl`` / ``wmrl`` is copied verbatim. The
  base-default test (TR-1.2) guarantees each config field name is also an
  ``AlgorithmPreset`` field, so iterating the config fields is the single source
  — there is no hardcoded field list here to drift.
* Dual-source convergence (``env_cfg`` authoritative): ``num_envs`` ←
  ``env.scene.num_envs``, ``goal_frames`` ← ``env.commands.goal_frames``,
  ``hist`` ← ``env.observations.hist``; ``wm_window`` ← ``wm.wm_window`` and
  ``lr`` ← ``wmrl.lr`` (both also carried by their configs — explicit for
  traceability).
* ``env_cfg`` ← ``env`` (the object itself; the Phase 7 serialization chain is
  reused downstream by ``cfg_to_dict``).
* Identity metadata (``task``/``robot``/``dynamics``/``gradient``) comes from
  the registry entry. ``g1`` is passed for symmetry / future multi-robot use;
  its ``spec`` property is consumed by the runner, not the adapter.
* IO / runtime fields (``play``/``log_every``/``seed``/``max_hours``/
  ``motion_dir``/``log_dir``/``run_dir``/``ckpt``/``resume``) and the deprecated
  ``term_overrides`` alias are NOT projected — they keep ``AlgorithmPreset()``
  defaults and remain CLI-overridable via ``with_overrides``.

Fail-loud (spec G6): if a config field name is not an ``AlgorithmPreset`` field
(ownership-table drift), projection raises ``TypeError`` naming the offenders
instead of silently dropping them.
"""
from __future__ import annotations

import dataclasses
from typing import Any


def _owned_updates(*cfgs: Any) -> dict[str, Any]:
    """Collect ``{field_name: value}`` from each config object."""
    updates: dict[str, Any] = {}
    for cfg in cfgs:
        for f in dataclasses.fields(cfg):
            updates[f.name] = getattr(cfg, f.name)
    return updates


def project_to_preset(g1, env, wm, envrl, wmrl, *, task, robot, dynamics, gradient):
    """Project the 5 configs + identity metadata into an AlgorithmPreset.

    Returns a fresh ``AlgorithmPreset`` (a copy, not a shared registry instance)
    so callers can mutate it via ``with_overrides`` without touching the source
    configs. Validation is left to the caller.
    """
    # Lazy import: mimic.config does not import the robots package, so there is
    # no cycle; keeping it out of module top-level preserves import ordering.
    from mimic.config import AlgorithmPreset

    preset_fields = {f.name for f in dataclasses.fields(AlgorithmPreset)}

    updates = _owned_updates(wm, envrl, wmrl)
    # Fail-loud FIRST: a config field that is not an AlgorithmPreset field means
    # the ownership table drifted. Check before any dual-source attribute access
    # (e.g. ``wm.wm_window``) so a malformed config raises the intended TypeError
    # rather than an AttributeError (spec G6).
    unknown = updates.keys() - preset_fields
    if unknown:
        raise TypeError(
            "project_to_preset: fields not present on AlgorithmPreset (update the "
            f"field-ownership table): {sorted(unknown)}"
        )
    # dual-source convergence (env_cfg authoritative for the env-side knobs)
    updates["num_envs"] = env.scene.num_envs
    updates["goal_frames"] = env.commands.goal_frames
    updates["hist"] = env.observations.hist
    updates["wm_window"] = wm.wm_window
    updates["lr"] = wmrl.lr
    # registry identity metadata
    updates["task"] = task
    updates["robot"] = robot
    updates["dynamics"] = dynamics
    updates["gradient"] = gradient
    # env_cfg assigned directly (Phase 7 serialization reused by cfg_to_dict)
    updates["env_cfg"] = env

    return dataclasses.replace(AlgorithmPreset(), **updates)

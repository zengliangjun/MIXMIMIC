"""Layer-4 algorithm presets for the G1 velocity task.

Velocity is a command-following task with a constant twist goal, so its preset
only pins the selection identity and the observation history that matches the
velocity env's actor group (``history_length=4``). Every other field keeps the
:class:`AlgorithmPreset` component defaults — the same defaults the tracking
``supermimic`` preset relies on. The env is constructed directly in
:func:`tasks.velocity.runtime.build_velocity_runtime` from
``tasks.velocity.config.g1.env_cfgs`` (``env_cfg`` stays ``None`` here), so no
new env_config codec is registered and the checkpoint schema is unchanged.

* ``supermimic`` — flat-terrain velocity baseline; the AC-5 construction target.
"""

from __future__ import annotations

from mimic.config import AlgorithmPreset

# Single velocity baseline preset. Unlike tracking (per-algorithm registry),
# velocity has one migrated config; keep a flat dict + accessors so the plugin
# surface (``get_preset`` / ``list_presets`` / ``deferred_flags``) is uniform.
PRESETS: dict[str, AlgorithmPreset] = {}

DEFERRED_FLAGS: dict[str, list[str]] = {
    "supermimic": [
        "imagined-rollout reward/obs/critic math (construction-only smoke per AC-5)",
    ],
}


def _make_supermimic() -> AlgorithmPreset:
    """Fresh velocity/G1 flat-terrain baseline preset (= component defaults)."""
    return AlgorithmPreset(
        task="velocity",
        robot="g1",
        dynamics="learned_wm",
        gradient="direct_bptt",
        backend="eager",
        hist=4,          # matches velocity env actor group history_length
        num_envs=1,      # smoke-friendly default; override for real runs
        env_cfg=None,    # env built directly in runtime; no codec / schema change
    )


def get_preset(name: str) -> AlgorithmPreset:
    """Return a fresh AlgorithmPreset for ``name`` (callers may mutate it)."""
    if name == "supermimic":
        return _make_supermimic()
    raise KeyError(f"unknown velocity preset {name!r}; available: {list_presets()}")


def list_presets() -> list[str]:
    return ["supermimic"]

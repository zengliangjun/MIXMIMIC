"""Assemble a training runner from a preset name + backend + CLI overrides.

Resolves the preset (Layer 4), applies command-line overrides, validates, picks the
device, and instantiates the registered runner. Only ``tracking`` / ``g1`` is wired in
Phase 0; other tasks/robots raise a clear error.
"""

from __future__ import annotations

import torch

from mimic.config import AlgorithmPreset, validate


def build_runner(preset_name: str = "supermimic", robot: str = "g1", task: str = "tracking",
                 backend: str | None = None, device: str | None = None,
                 overrides: dict | None = None) -> object:
    if task != "tracking":
        raise NotImplementedError(f"task {task!r} not available in Phase 0 (only 'tracking')")
    if robot != "g1":
        raise NotImplementedError(f"robot {robot!r} not available in Phase 0 (only 'g1')")

    # importing the runner modules registers them in mimicore.registry.RUNNERS
    import tasks.tracking.rl.runner  # noqa: F401
    # importing the dynamics/gradient packages registers concrete impls in
    # DYNAMICS / GRADIENTS — must happen before validate() + runner construction
    # so registry-backed lookups see populated tables (spec F1.4 / F4).
    import tasks.tracking.dynamics  # noqa: F401  -- registers "learned_wm" / "toy" (Phase 3)
    import tasks.tracking.gradients  # noqa: F401  -- registers "direct_bptt" / "perrow_clip_target" (Phase 3)
    import tasks.tracking.rl.cuda_graph_runner  # noqa: F401  -- registers "cuda_graph" (Phase 1b-2)
    import tasks.tracking.rl.jax_runner  # noqa: F401  -- registers "jax_1gpu" (Phase 1b-3)
    from tasks.tracking.config.g1 import get_preset
    from mimicore.registry import get_runner

    cfg: AlgorithmPreset = get_preset(preset_name)
    if backend is not None:
        cfg = cfg.with_overrides(backend=backend)
    if overrides:
        cfg = cfg.with_overrides(**overrides)
    validate(cfg)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    runner_cls = get_runner(cfg.selection.backend)
    runner = runner_cls(cfg, device)
    runner.preset_name = preset_name   # audit metadata written into checkpoint args
    return runner

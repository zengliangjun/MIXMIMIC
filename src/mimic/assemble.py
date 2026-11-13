"""Assemble a training runner from a preset name + backend + CLI overrides.

Resolves the preset (Layer 4), applies command-line overrides, validates, picks the
device, and instantiates the registered runner. Only ``tracking`` / ``g1`` is wired in
Phase 0; other tasks/robots raise a clear error.
"""

from __future__ import annotations

import os
import sys

import torch

from mimic.config import AlgorithmPreset, validate

# debuggers that inject themselves into the running process; when present we
# treat the run as a debug session (see _disable_sim_cuda_graph_if_debugging)
_DEBUGGER_MODULES = ("pydevd", "debugpy", "_pydevd_bundle", "pydevd_console")


def _disable_sim_cuda_graph_if_debugging(device: str) -> None:
    """Skip mjlab sim CUDA-graph capture when running under a debugger.

    mjlab's :class:`~mjlab.sim.Simulation` captures ``mjwarp.forward`` (including
    the solver's ``wp.capture_while`` loop) into a CUDA conditional-body graph.
    That graph only allows kernel/memcpy/memset nodes — any debugger-induced
    allocation or free recorded during capture makes validation raise
    ``RuntimeError: Conditional body graph contains an unsupported operation
    (memory deallocation)``, which crashes ``build_runner`` in IDE debug sessions
    while the same command runs fine from a terminal.

    Captured graphs are also impossible to step through interactively, so running
    the sim eagerly under a debugger is the correct trade-off. We disable the
    Warp memory pool (mjlab's ``_should_use_cuda_graph`` then returns ``False``)
    which makes ``create_graph`` a no-op. Normal (non-debug) runs keep fast
    captured graphs. Set ``MIXMIMIC_NO_CUDA_GRAPH=1`` to force this behaviour
    explicitly (e.g. if auto-detection misses an attach-to-process session).
    """
    forced = os.environ.get("MIXMIMIC_NO_CUDA_GRAPH") == "1"
    if not forced and not any(m in sys.modules for m in _DEBUGGER_MODULES):
        return
    if not device.startswith("cuda"):
        return
    try:
        import warp
        # affects any device initialised lazily after this point
        warp.config.enable_mempools_at_init = False
        # affects a device that may already have been initialised
        warp.set_mempool_enabled(device, False)
    except Exception as exc:  # pragma: no cover - best-effort, never break the run
        print(f"[mimic] warning: could not disable sim CUDA graph capture: {exc}", flush=True)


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
    # IDE debug sessions crash inside the sim's CUDA-graph capture; run eagerly
    # when a debugger is attached (no-op for normal runs). Must run before the
    # runner constructs the Simulation, which is where capture happens.
    _disable_sim_cuda_graph_if_debugging(device)
    runner_cls = get_runner(cfg.selection.backend)
    runner = runner_cls(cfg, device)
    runner.preset_name = preset_name   # audit metadata written into checkpoint args
    return runner

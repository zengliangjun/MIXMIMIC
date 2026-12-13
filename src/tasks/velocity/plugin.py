"""Composition of the velocity/G1 task with the generic training framework."""

from __future__ import annotations

from dataclasses import dataclass

from mimic.plugins import register_task


@dataclass(frozen=True)
class VelocityG1Plugin:
    task: str = "velocity"
    robot: str = "g1"

    def register_components(self) -> None:
        import mimic.rl.dynamics  # noqa: F401
        import mimic.rl.gradients  # noqa: F401
        import mimic.rl.runners  # noqa: F401  -- @register_runner side-effects

    def build_runtime(self, cfg, device):
        from tasks.velocity.runtime import build_velocity_runtime

        return build_velocity_runtime(cfg, device)

    def get_preset(self, name: str):
        from tasks.velocity.config.g1 import get_preset

        return get_preset(name)

    def list_presets(self) -> list[str]:
        from tasks.velocity.config.g1 import list_presets

        return list_presets()

    def deferred_flags(self, name: str) -> list[str]:
        from tasks.velocity.config.g1 import DEFERRED_FLAGS

        return DEFERRED_FLAGS.get(name, [])


PLUGIN = VelocityG1Plugin()
register_task(PLUGIN)

__all__ = ["PLUGIN", "VelocityG1Plugin"]

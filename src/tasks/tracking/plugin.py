"""Composition of the tracking/G1 task with the generic training framework."""

from __future__ import annotations

from dataclasses import dataclass

from mimic.env_config import register_env_config
from mimic.plugins import register_task
from mimicenv.config.env_cfg import TrackingEnvCfg, env_cfg_from_dict, env_cfg_to_dict


@dataclass(frozen=True)
class TrackingG1Plugin:
    task: str = "tracking"
    robot: str = "g1"

    def register_components(self) -> None:
        import mimic.rl.dynamics  # noqa: F401
        import mimic.rl.gradients  # noqa: F401
        import mimic.rl.runners  # noqa: F401  -- @register_runner side-effects

    def build_runtime(self, cfg, device):
        from tasks.tracking.runtime import build_tracking_runtime

        return build_tracking_runtime(cfg, device)

    def get_preset(self, name: str):
        from tasks.tracking.config.g1 import get_preset

        return get_preset(name)

    def list_presets(self) -> list[str]:
        from tasks.tracking.config.g1 import list_presets

        return list_presets()

    def deferred_flags(self, name: str) -> list[str]:
        from tasks.tracking.config.g1 import DEFERRED_FLAGS

        return DEFERRED_FLAGS.get(name, [])


PLUGIN = TrackingG1Plugin()
register_task(PLUGIN)
register_env_config("tracking", TrackingEnvCfg, env_cfg_to_dict, env_cfg_from_dict)

__all__ = ["PLUGIN", "TrackingG1Plugin"]

"""SuperMimic algorithm package — registers its 5 config entry-points at import.

Importing this package (triggered lazily by :func:`registry.load_algo_configs`)
runs :func:`register_algo`, exactly like the dynamics / gradient registries in
``mimic.config``.
"""
from __future__ import annotations

from tasks.tracking.config.robots.g1.registry import register_algo

register_algo(
    "supermimic",
    g1_cfg="tasks.tracking.config.robots.g1.g1_cfg:G1RobotCfg",
    env_cfg="tasks.tracking.config.robots.g1.supermimic.env_cfg:make_env_cfg",
    wm_cfg="tasks.tracking.config.robots.g1.supermimic.wm_cfg:SuperMimicWMCfg",
    envrl_cfg="tasks.tracking.config.robots.g1.supermimic.envrl_cfg:SuperMimicEnvRLCfg",
    wmrl_cfg="tasks.tracking.config.robots.g1.supermimic.wmrl_cfg:SuperMimicWMRLCfg",
)

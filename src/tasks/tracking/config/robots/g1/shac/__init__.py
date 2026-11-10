"""shac algorithm package — registers its 5 config entry-points at import.

Importing this package (triggered lazily by :func:`registry.load_algo_configs`)
runs :func:`register_algo`. shac is NablaMimic **without** the action-target
recipe: it subclasses NablaMimic's config classes (sharing ``horizon=64``,
``action_noise=0.05``, ``iterations=400_000``) and resets the action-target
fields back to the base defaults. Its gradient is the registry default
``direct_bptt`` (passed explicitly for traceability).
"""
from __future__ import annotations

from tasks.tracking.config.robots.g1.registry import register_algo

register_algo(
    "shac",
    g1_cfg="tasks.tracking.config.robots.g1.g1_cfg:G1RobotCfg",
    env_cfg="tasks.tracking.config.robots.g1.shac.env_cfg:make_env_cfg",
    wm_cfg="tasks.tracking.config.robots.g1.shac.wm_cfg:ShacWMCfg",
    envrl_cfg="tasks.tracking.config.robots.g1.shac.envrl_cfg:ShacEnvRLCfg",
    wmrl_cfg="tasks.tracking.config.robots.g1.shac.wmrl_cfg:ShacWMRLCfg",
    gradient="direct_bptt",
)

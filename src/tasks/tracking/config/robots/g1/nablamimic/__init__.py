"""NablaMimic algorithm package — registers its 5 config entry-points at import.

Importing this package (triggered lazily by :func:`registry.load_algo_configs`)
runs :func:`register_algo`. NablaMimic uses the ``perrow_clip_target``
action-target gradient recipe (vs. the registry default ``direct_bptt``), so
``gradient`` is set explicitly here; ``task`` / ``robot`` / ``dynamics`` take the
registry defaults (they coincide with the legacy preset, verified by the frozen
baseline fixture).
"""
from __future__ import annotations

from tasks.tracking.config.robots.g1.registry import register_algo

register_algo(
    "nablamimic",
    g1_cfg="tasks.tracking.config.robots.g1.g1_cfg:G1RobotCfg",
    env_cfg="tasks.tracking.config.robots.g1.nablamimic.env_cfg:make_env_cfg",
    wm_cfg="tasks.tracking.config.robots.g1.nablamimic.wm_cfg:NablaMimicWMCfg",
    envrl_cfg="tasks.tracking.config.robots.g1.nablamimic.envrl_cfg:NablaMimicEnvRLCfg",
    wmrl_cfg="tasks.tracking.config.robots.g1.nablamimic.wmrl_cfg:NablaMimicWMRLCfg",
    gradient="perrow_clip_target",
)

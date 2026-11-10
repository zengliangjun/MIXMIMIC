"""instantTrack algorithm package — registers its 5 config entry-points at import.

Importing this package (triggered lazily by :func:`registry.load_algo_configs`)
runs :func:`register_algo`.
"""
from __future__ import annotations

from tasks.tracking.config.robots.g1.registry import register_algo

register_algo(
    "instanttrack",
    g1_cfg="tasks.tracking.config.robots.g1.g1_cfg:G1RobotCfg",
    env_cfg="tasks.tracking.config.robots.g1.instanttrack.env_cfg:make_env_cfg",
    wm_cfg="tasks.tracking.config.robots.g1.instanttrack.wm_cfg:InstantTrackWMCfg",
    envrl_cfg="tasks.tracking.config.robots.g1.instanttrack.envrl_cfg:InstantTrackEnvRLCfg",
    wmrl_cfg="tasks.tracking.config.robots.g1.instanttrack.wmrl_cfg:InstantTrackWMRLCfg",
)

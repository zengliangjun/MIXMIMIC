"""blinkmimic algorithm package — registers its 5 config entry-points at import.

Importing this package (triggered lazily by :func:`registry.load_algo_configs`)
runs :func:`register_algo`. blinkmimic's config classes subclass instantTrack's
(parent-child inheritance), so only the [main] subset diffs are declared here.
"""
from __future__ import annotations

from tasks.tracking.config.robots.g1.registry import register_algo

register_algo(
    "blinkmimic",
    g1_cfg="tasks.tracking.config.robots.g1.g1_cfg:G1RobotCfg",
    env_cfg="tasks.tracking.config.robots.g1.blinkmimic.env_cfg:make_env_cfg",
    wm_cfg="tasks.tracking.config.robots.g1.blinkmimic.wm_cfg:BlinkMimicWMCfg",
    envrl_cfg="tasks.tracking.config.robots.g1.blinkmimic.envrl_cfg:BlinkMimicEnvRLCfg",
    wmrl_cfg="tasks.tracking.config.robots.g1.blinkmimic.wmrl_cfg:BlinkMimicWMRLCfg",
)

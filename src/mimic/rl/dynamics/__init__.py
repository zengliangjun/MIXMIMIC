"""Dynamics registry package (L2 axis A).

Importing this package registers the concrete dynamics into
``mimicore.registry.DYNAMICS``. ``assemble.py`` imports it before building the
runner, mirroring the runner-registration pattern.
"""

from mimic.rl.dynamics.base import DynamicsModel  # noqa: F401
import mimic.rl.dynamics.learned_wm  # noqa: F401  -- registers "learned_wm"
import mimic.rl.dynamics.toy  # noqa: F401  -- registers "toy"

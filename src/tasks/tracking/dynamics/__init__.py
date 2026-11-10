"""Dynamics registry package (L2 axis A).

Importing this package registers the concrete dynamics into
``mimicore.registry.DYNAMICS``. ``assemble.py`` imports it before building the
runner, mirroring the runner-registration pattern.
"""

from tasks.tracking.dynamics.base import DynamicsModel  # noqa: F401
import tasks.tracking.dynamics.learned_wm  # noqa: F401  -- registers "learned_wm"
import tasks.tracking.dynamics.toy  # noqa: F401  -- registers "toy"

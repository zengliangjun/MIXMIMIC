"""Gradient registry package (L2 axis B).

Importing this package registers the concrete gradient processors into
``mimicore.registry.GRADIENTS``.
"""

from tasks.tracking.gradients.base import GradientProcessor  # noqa: F401
import tasks.tracking.gradients.direct_bptt  # noqa: F401  -- registers "direct_bptt" (Phase 3)
import tasks.tracking.gradients.perrow_clip_target  # noqa: F401  -- registers "perrow_clip_target" (Phase 3)
import tasks.tracking.gradients.ppo  # noqa: F401  -- registers "ppo" (Phase 10 B2 / AC-8)

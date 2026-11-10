"""L2 axis B: the ``GradientProcessor`` Protocol (policy-gradient recipe).

The runner's ``policy_update`` delegates gradient computation to
``GradientProcessor.process`` so ``direct_bptt`` and ``perrow_clip_target``
are interchangeable (spec F3 / ``docs/02_module_spec.md`` §5.2).
"""

from __future__ import annotations

from typing import Any, Protocol


class GradientProcessor(Protocol):
    """Produces a policy-parameter update from an imagined rollout."""

    def process(self, runner: Any, rollout_data: Any) -> None:
        """Update ``runner``'s policy parameters in place (zero-grad → backward
        → clip → optimizer step). Returns nothing; the caller reads detached
        stats off ``runner`` afterward."""
        ...

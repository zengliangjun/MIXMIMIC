"""``learned_wm`` dynamics: the runner's trained WorldModel is the dynamics.

Registered as ``"learned_wm"``. The adapter holds the already-built
``WorldModel`` (constructed by the runner so wm-training / running-norms stay
owned by the runner) and forwards ``step`` to it. This makes the pre-Phase-3
hardcoded ``self.wm.step`` call in ``_imag_step`` go through the registry with
zero behavior change (AC-7 regression guard).
"""

from __future__ import annotations

from mimicore.registry import register_dynamics


@register_dynamics("learned_wm")
class LearnedWorldModelDynamics:
    """Imagined-rollout dynamics = the learned WorldModel (SuperMimic / instantTrack)."""

    def __init__(self, wm):
        self.wm = wm

    def step(self, S, a, a_prev, xi_norm):
        return self.wm.step(S, a, a_prev, xi_norm)

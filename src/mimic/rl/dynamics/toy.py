"""``toy`` dynamics: a trivial differentiable model for pluggability testing.

Registered as ``"toy"`` (spec F2.2 / roadmap 验收 L135). No parameters, no
training. Adds a tiny action-dependent increment to the joint positions so the
action→state gradient path is real (``a.grad`` flows through), while every
state component keeps its shape — proving a new dynamics only needs to
implement ``step`` and the runner runs unchanged.
"""

from __future__ import annotations

from mimicore.registry import register_dynamics


@register_dynamics("toy")
class ToyDynamics:
    # State layout S = (p, R, v, w, q, qd) per mimicore.state; q is index 4.
    _Q_INDEX = 4

    def __init__(self, wm=None):
        # wm is accepted (uniform construction contract) but unused: toy has no
        # learned model. The runner still builds its real WM for data collection.
        del wm

    def step(self, S, a, a_prev, xi_norm):
        del a_prev, xi_norm  # toy ignores them
        return tuple((s + 0.01 * a) if i == self._Q_INDEX else s.clone() for i, s in enumerate(S))

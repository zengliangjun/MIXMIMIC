"""L2 axis A: the ``DynamicsModel`` Protocol (imagined-rollout dynamics).

Defined here so every dynamics implementation (learned WM, exact sim, toy)
shares one interface and the runner only depends on ``.step`` (spec F2 /
``docs/02_module_spec.md`` §5.1). Phase 3 populates the registry with
``learned_wm`` and ``toy``; ``exact_sim`` is deferred (needs ``nablaengine``).
"""

from __future__ import annotations

from typing import Any, Protocol


class DynamicsModel(Protocol):
    """Differentiable imagined-rollout dynamics.

    The signature matches the existing ``WorldModel.step(S, a, a_prev, xi_n)``
    so wrapping it is a no-op and ``nets.py`` is untouched.
    """

    def step(self, S: Any, a: Any, a_prev: Any, xi_norm: Any) -> Any:
        """Return the next state ``S1`` (differentiable; BPTT passes through)."""
        ...

    def fit_step(self, windows: dict) -> Any:
        """Scalar loss to backprop for *learned* dynamics only (exact/toy: unused)."""
        ...

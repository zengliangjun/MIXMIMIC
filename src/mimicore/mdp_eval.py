"""Dual-state term glue: dispatch analytic reward/termination/observation terms.

Both the simulator (:class:`tasks.tracking.rl.env.TrackingSim.step`) and imagined
rollouts (after ``wm.step``) call :func:`eval_terms` with the *same* term
definitions. Because each term is a pure function of ``(S, motion, f, a, a_prev,
xi)``, the two call sites are numerically isomorphic — this is the dual-state
contract (``docs/02_module_spec.md`` §4). It is also why one evaluator serves
every dynamics backend.
"""

from __future__ import annotations


def eval_terms(terms: dict, S, motion, f, *, a=None, a_prev=None, xi=None) -> dict:
    """Run every term in ``terms`` on the given state; return ``name -> tensor``.

    ``terms`` maps a name to any object exposing ``.func`` and ``.params`` — all of
    mjlab's ``RewardTermCfg`` / ``ObservationTermCfg`` / ``TerminationTermCfg`` do.
    Each func is invoked as ``func(S, motion, f, a=a, a_prev=a_prev, xi=xi,
    **cfg.params)``. Terms that do not need ``a``/``a_prev``/``xi`` accept and
    ignore them (via ``**_``) so every term shares one call convention.
    """
    out = {}
    for name, cfg in terms.items():
        out[name] = cfg.func(S, motion, f, a=a, a_prev=a_prev, xi=xi, **cfg.params)
    return out


def aggregate_reward(term_values: dict, weights: dict):
    """Weighted sum of reward-term values: ``Σ weights[name] * term_values[name]``.

    Pure scheduling — no reward numerics live here. Per-step CONTROL_DT scaling is
    folded into the per-term weights by the task layer, so that
    ``aggregate_reward(eval_terms(reward_terms, ...), reward_weights)`` equals the
    simulator's per-step reward bit-for-bit.
    """
    items = list(weights.items())
    r = items[0][1] * term_values[items[0][0]]
    for name, w in items[1:]:
        r = r + w * term_values[name]
    return r

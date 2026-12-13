"""The task-runtime contract: everything a generic runner asks of a concrete task.

The runner skeleton (in :mod:`mimic.rl.runners`) must not import a concrete task
package or a concrete simulator. Instead it receives a :class:`RuntimeBundle`
from the task plugin's ``build_runtime(cfg, device)`` and talks only to the
bundle's attributes. This is the single seam that keeps task semantics (reward /
observation / termination / goal / env construction) out of the generic loop.

Why a bundle and not many small callbacks: the existing tracking runner already
aggregates its task-side objects (``mdp`` / ``motion`` / ``spec`` / ``layout`` /
``terms``) and passes them around by attribute. Keeping that shape lets the
tracking migration be a pure move (the bundle holds exactly what the runner used
to build inline), so tracking numerics stay bit-exact. A future task (e.g.
velocity) supplies a bundle whose objects satisfy the same duck-typed surface.

Bundle fields are grouped by which runner phase consumes them; see each field's
docstring. ``env`` / ``mdp`` / ``motion`` are duck-typed — the runner calls a
fixed method surface documented below, and concrete tasks implement it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class RuntimeBundle:
    """Everything a generic runner needs from one concrete task/robot.

    Constructed by ``TaskPlugin.build_runtime(cfg, device)`` and owned by the
    runner for its lifetime. Field grouping:

    **Environment** (consumed by ``collect`` / ``evaluate``):
      ``env`` must expose ``observe() -> o``, ``ep_step``, ``f``, ``state()``,
      ``step(a) -> dict``, ``reset(ids)``, ``eval_mode``, ``ep_ret``. ``sim_cfg``
      and ``terms`` are handed to the env constructor by the task itself.

    **Semantics** (consumed by the imagined-rollout trainers):
      ``mdp`` exposes ``reward`` / ``soft_termination`` / ``obs`` / ``add_noise`` /
      ``critic_features`` plus ``obs_dim`` / ``critic_extra`` / ``obs_cfg`` /
      ``feet`` / ``tcfg``. ``motion`` exposes ``goal(f, K)`` / ``goal_dim(K)`` /
      ``anchor_rel_6d`` / ``clip_end`` / ``clip_id`` (duck-typed; a command-based
      task implements ``goal`` from its constant twist and may stub the rest).

    **Robot**: ``spec`` / ``kin`` / ``layout`` (``dim`` / ``normalize`` /
      ``slices``) build the networks and buffer shapes.

    **Task-specific training injection**: ``mirror`` (or ``None``),
      ``max_step_reward`` (normalizes sim returns; replaces a task module
      constant), ``reward_term`` (callable ``(mdp, cfg, S, f, a, a_prev) ->
      (r, d)`` carrying the task's termination-penalty branch), ``ref_skip_cfg``
      (or ``None``), ``feet`` (tracked-body index list, or ``None`` if the task
      reads ``mdp.feet``), ``env_factory`` (callable ``(num_envs, **kwargs) ->
      env`` used to build auxiliary envs such as the eprobe probe sim; ``None``
      when the task never builds one).
    """

    env: Any
    sim_cfg: Any
    terms: Any
    mdp: Any
    motion: Any
    spec: Any
    kin: Any
    layout: Any
    mirror: Any | None = None
    max_step_reward: float = 1.0
    reward_term: Callable[..., Any] | None = None
    ref_skip_cfg: Any | None = None
    feet: list[int] | None = None
    env_factory: Callable[..., Any] | None = None


__all__ = ["RuntimeBundle"]

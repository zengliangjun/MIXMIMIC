"""Tracking task config: generic Layer-1/2/3 modules + per-robot subpackages.

Generic (robot-agnostic) modules live directly here:

* :mod:`tasks.tracking.config.term_set` — Layer-1: dual-state :class:`TermSet`,
  :func:`make_base_env_cfg`, :func:`make_scene_cfg`, :func:`make_sim` (also owns
  :class:`TerminationsCfg`, so Layer-1 needs no upward import).
* :mod:`tasks.tracking.config.runtime` — Layer-2: :func:`build_runtime` assembles a
  spec/kin/motion/layout/mdp/sim_cfg/terms runtime from any
  :class:`~mimicore.robot.RobotSpec`.
* :mod:`tasks.tracking.config.env_cfg` / :mod:`tasks.tracking.config.motion_cfg` /
  :mod:`tasks.tracking.config.term_overrides` — Layer-3 declarative component configs.

Per-robot bindings live in subpackages (e.g. :mod:`tasks.tracking.config.g1`), which
own the robot :class:`~mimicore.robot.RobotSpec` and wrap :func:`build_runtime`.
"""

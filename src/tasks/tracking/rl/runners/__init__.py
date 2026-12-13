"""Tracking-task runner-side helpers kept out of the generic layer.

The generic runner backends (``eager`` / ``cuda_graph`` / ``jax``) now live in
:mod:`mimic.rl.runners` and are registered by importing that package. This package
only holds tracking-specific pieces injected into the generic runner through
:class:`mimic.rl.task_runtime.RuntimeBundle` — e.g. :func:`reward_term`.
"""

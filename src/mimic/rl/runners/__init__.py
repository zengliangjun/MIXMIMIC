"""Generic training-loop backends (task-agnostic).

Importing this package registers every backend in :mod:`mimicore.registry`
(side-effect): ``eager``, ``cuda_graph`` and ``jax_1gpu``. ``build_runner`` then
picks one via ``cfg.selection.backend``. The eager backend is the base class;
``cuda_graph`` subclasses it; ``jax`` is independent.

Concrete tasks (tracking / velocity) are reached only through
:class:`mimic.rl.task_runtime.RuntimeBundle`, injected by the task plugin's
``build_runtime`` — no task package is imported here.

Where to look
-------------
* ``eager.py``       — :class:`EagerRunner`, the reference SuperMimic loop (base).
* ``cuda_graph.py``  — :class:`CUDAGraphRunner`, captures wm/policy updates into a
  CUDA graph (+ the ``Graphed`` capture wrapper).
* ``jax.py``         — :class:`JaxRunner`, the minimal jax/XLA backend.
* ``eprobe.py``      — :class:`EprobeMixin`, evaluation-guided reset steering.
* ``policy_trainer.py`` — :class:`PolicyTrainer`, the imagined-rollout policy/critic math.
* ``wm_trainer.py``  — :class:`WorldModelTrainer`, the world-model fit step.
* ``ema.py`` / ``lr_sched.py`` — pure EMA / LR-schedule math.
"""

from . import cuda_graph, eager, jax  # noqa: F401  -- @register_runner side-effects

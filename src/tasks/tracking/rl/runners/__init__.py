"""Training-loop backends for the tracking task.

Importing this package registers every backend in :mod:`mimicore.registry`
(side-effect): ``eager``, ``cuda_graph`` and ``jax_1gpu``. ``build_runner`` then
picks one via ``cfg.selection.backend``. The eager backend is the base class;
``cuda_graph`` subclasses it; ``jax`` is independent.

Where to look
-------------
* ``eager.py``       — :class:`EagerRunner`, the reference SuperMimic loop (base).
* ``cuda_graph.py``  — :class:`CUDAGraphRunner`, captures wm/policy updates into a
  CUDA graph (+ the ``Graphed`` capture wrapper).
* ``jax.py``         — :class:`JaxRunner`, the minimal jax/XLA backend.
"""

from . import cuda_graph, eager, jax  # noqa: F401  -- @register_runner side-effects

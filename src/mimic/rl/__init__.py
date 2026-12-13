"""Generic (task-agnostic) reinforcement-learning building blocks.

This subpackage holds the training-loop runner skeleton and the ``TaskRuntime``
contract that concrete tasks plug into. Nothing here may import a concrete task
package (``tasks.*``) or a concrete simulator (``mimicenv.env``); the boundary is
enforced by ``tests/test_package_boundaries.py``.
"""

"""G1 robot config package (Phase 8).

Holds the per-algorithm preset packages (``supermimic`` / ``instanttrack`` /
``blinkmimic`` / ``nablamimic`` / ``shac``), each expressing its algorithm
directly as an :class:`AlgorithmPreset` via a ``make_preset`` factory in
``<algo>/preset.py`` and registering it at import.

The shared, robot-agnostic algorithm registry (``register_algo`` /
``assemble_algo`` / ``list_algos``) lives one level up at
:mod:`tasks.tracking.config.robots.registry`. The G1 RobotSpec source-of-truth
lives in :mod:`tasks.tracking.config.robots.g1.assets.g1_spec`.

NOTE: this ``__init__`` does NOT import the algorithm subpackages at module load
time — registration is triggered lazily inside ``assemble_algo`` (importing them
here would create a cycle). Import the submodule you need explicitly.
"""

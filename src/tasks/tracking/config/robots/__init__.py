"""Per-robot config packages (e.g. ``robots.g1``).

This level owns the shared, robot-agnostic algorithm-preset
:mod:`registry` (``register_algo`` / ``assemble_algo`` / ``list_algos``); each
robot subdir (e.g. ``g1``) holds per-algorithm ``preset`` packages that register
a single :class:`AlgorithmPreset` factory at import, plus any robot-specific
assets (e.g. ``g1/assets/g1_spec`` — the G1 RobotSpec source-of-truth).
"""

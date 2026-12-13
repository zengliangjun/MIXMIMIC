"""Per-robot config packages (e.g. ``robots.g1``).

This level owns the tracking discovery adapter in :mod:`registry`; each robot
subdir (e.g. ``g1``) holds per-algorithm ``preset`` packages that register a
single :class:`AlgorithmPreset` factory at import. Robot entity specs live in
:mod:`mimicenv.robots`.
"""

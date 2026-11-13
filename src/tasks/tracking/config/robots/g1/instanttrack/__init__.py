"""instantTrack algorithm package — registers its preset factory at import.

Importing this package (triggered lazily by :func:`registry.assemble_algo`)
runs :func:`register_algo`. The algorithm is expressed directly as an
:class:`AlgorithmPreset` in :mod:`.preset`.
"""
from __future__ import annotations

from tasks.tracking.config.robots.registry import register_algo

from .preset import make_preset

register_algo("instanttrack", make_preset)

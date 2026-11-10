"""MIXMIMIC top-level package: CLI entry (``python -m mimic.train``) and assembly.

Importing :mod:`mimic` does *not* import the task packages; ``assemble`` pulls in the
requested task/robot/preset lazily so unknown backends degrade with a clear error.
"""

__all__ = []

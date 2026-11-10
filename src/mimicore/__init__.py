"""mimicore — the L1 frozen skeleton shared by every MIXMIMIC task.

Importing this package asserts the version lock (see :mod:`mimicore._version`):
the running env must match ``requirements-lock.txt`` or import fails loudly.

Phase 0 will populate this package with: State, ReferenceMotion,
DifferentiableFK, ReplayBuffer, mdp_eval (dual-state term glue), RunningNorm,
and the extended registry. See docs/02_module_spec.md.
"""

from mimicore._version import (
    REQUIRED_VERSIONS,
    __version__,
    assert_locked_versions,
)

__all__ = ["__version__", "assert_locked_versions", "REQUIRED_VERSIONS"]

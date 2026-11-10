"""Runtime version guard for MIXMIMIC.

mjlab and the numerically-critical stack are pinned to exact versions
(see ``requirements-lock.txt``). Importing :mod:`mimicore` asserts that the
running env matches the lock; a mismatch fails loudly at startup instead of
silently producing non-reproducible numerics (design principle: *config is
fact, no silent fallback*).

CI-only override (cross-version matrix): set env ``MIXMIMIC_SKIP_VERSION_CHECK=1``.
"""

from __future__ import annotations

import importlib.metadata as _im
import os

__version__ = "0.1.0"

# Single source of truth for the lock — must stay in sync with
# requirements-lock.txt and pyproject.toml [project.dependencies].
# These are the packages whose version affects training numerics / the
# equivalence acceptance (fp32 2e-5 vs reference curves).
REQUIRED_VERSIONS: dict[str, str] = {
    "mjlab": "1.3.0",
    "torch": "2.10.0+cu128",
    "mujoco": "3.12.0",
    "mujoco-warp": "3.8.0.2",
    "warp-lang": "1.12.1",
    "numpy": "2.4.4",
}


def _installed_version(pkg: str) -> str | None:
    try:
        return _im.version(pkg)
    except _im.PackageNotFoundError:
        return None


def assert_locked_versions(strict: bool = True) -> None:
    """Assert the running env matches ``REQUIRED_VERSIONS``.

    Args:
        strict: if True (default) raise RuntimeError on mismatch; otherwise
            emit a warning. Used by tests that deliberately probe other versions.
    """
    if os.environ.get("MIXMIMIC_SKIP_VERSION_CHECK") == "1":
        return
    mismatches: list[str] = []
    for pkg, want in REQUIRED_VERSIONS.items():
        got = _installed_version(pkg)
        if got != want:
            mismatches.append(f"  {pkg:14s} want={want!r:18s} got={got!r}")
    if mismatches:
        msg = (
            "MIXMIMIC version-lock violation: the running env does not match "
            "requirements-lock.txt.\n"
            + "\n".join(mismatches)
            + "\nFix:  bash scripts/verify_env.sh   ;   then run "
            "`pip install -r requirements-lock.txt` inside env `mjlab_py313`.\n"
            "CI-only override: MIXMIMIC_SKIP_VERSION_CHECK=1 ."
        )
        if strict:
            raise RuntimeError(msg)
        import warnings

        warnings.warn(msg, stacklevel=2)


# Fail-loud at import time.
assert_locked_versions()

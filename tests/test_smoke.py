"""Smoke tests: version guard fires, mimicore imports cleanly (Phase 0 S0)."""

from __future__ import annotations


def test_mimicore_imports_and_guard_passes():
    import mimicore

    # Version guard runs at import time; reaching here means the env matches
    # the lock (or MIXMIMIC_SKIP_VERSION_CHECK=1, which CI should not set).
    assert mimicore.__version__
    assert "mjlab" in mimicore.REQUIRED_VERSIONS
    assert mimicore.REQUIRED_VERSIONS["mjlab"] == "1.3.0"


def test_guard_fails_on_drift(monkeypatch):
    """The version guard must fail loudly (no silent fallback) on drift."""
    import mimicore._version as v

    monkeypatch.setitem(v.REQUIRED_VERSIONS, "mjlab", "9.9.9")
    try:
        v.assert_locked_versions(strict=True)
    except RuntimeError:
        return
    raise AssertionError("guard should have raised RuntimeError on version drift")

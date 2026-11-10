"""Self-tests for tests/equiv/ (Phase 4, AC-1: TR-1.1, TR-1.2).

Verifies the harness imports, all three modes are usable, the bf16 threshold is
a *calibrated* quantity (not a hardcoded magic number), and assert_close passes
in-tolerance inputs while rejecting out-of-tolerance ones.
"""

from __future__ import annotations

import pytest
import torch

from tests import equiv
from tests.equiv import assert_close, calibrate_bf16, max_rel, perturb_ulp


def test_modes_api_present():
    assert equiv.MODES == ("exact", "fp32", "bf16")
    assert equiv.TOL["exact"] == 1e-6
    assert equiv.TOL["fp32"] == 2e-5


def test_bf16_threshold_is_calibrated_not_hardcoded():
    torch.manual_seed(0)
    lin = torch.nn.Linear(8, 4)
    x = torch.randn(16, 8)

    def fn(inp):
        return torch.relu(lin(inp))

    cal = calibrate_bf16(fn, (x,))
    # threshold derived from measured own-bf16 error and 2-ulp chaos floor
    assert cal["threshold"] == pytest.approx(
        max(cal["own_bf16_err"], cal["chaos_floor"], 1e-3), rel=0, abs=0
    )
    assert cal["threshold"] > 0
    # perturb_ulp actually moves the inputs (chaos floor is measured on real deltas)
    xp = perturb_ulp(x, seed=1, ulps=2.0)
    assert not torch.equal(x, xp)
    assert max_rel(fn(xp), fn(x))[0] >= 0.0


@pytest.mark.parametrize("mode", ["exact", "fp32", "bf16"])
def test_assert_close_passes_in_tolerance(mode):
    a = torch.ones(4, 4)
    b = a + 1e-9  # well inside every mode's tolerance
    assert_close(a, b, mode)


@pytest.mark.parametrize("mode", ["exact", "fp32"])
def test_assert_close_rejects_out_of_tolerance(mode):
    a = torch.zeros(4, 4)
    b = a + 1.0  # far outside exact/fp32 tolerances
    with pytest.raises(AssertionError):
        assert_close(a, b, mode)


def test_assert_close_bf16_rejects_large_divergence():
    # bf16 calibrated threshold is small (~1e-3 floor for a tiny MLP); a 1.0
    # divergence must fail even without an explicit tol.
    a = torch.zeros(8, 4)
    b = a + 1.0
    with pytest.raises(AssertionError):
        assert_close(a, b, "bf16")


def test_unknown_mode_raises():
    with pytest.raises(ValueError, match="unknown equiv mode"):
        assert_close(torch.zeros(2), torch.zeros(2), "bogus")

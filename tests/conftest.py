"""Pytest configuration: make `src/` importable and isolate test state.

- Adds `src/` to sys.path so `mimicore` / `tasks` / `mimic` resolve from source
  (an editable install `pip install -e . --no-deps` is also fine).
- Adds the instantTrack source tree so tests can use it as the numerical oracle.
- Autouse fixture resets the global RNG and the instantTrack reference module's
  mutable globals before every test, keeping tests order-independent.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

_ROOT = Path(__file__).resolve().parent.parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

_INSTANTTRACK_SRC = Path("/home/lyenbot/workspace/MOTION/MIMIC/instantTrack/src")
if str(_INSTANTTRACK_SRC) not in sys.path:
    sys.path.insert(0, str(_INSTANTTRACK_SRC))

# Populate the DYNAMICS / GRADIENTS registries for the whole test session the
# way assemble.py does at runtime, so registry-backed validate() and direct
# registry tests see the same populated tables a real run would (Phase 3).
import tasks.tracking.dynamics  # noqa: F401,E402
import tasks.tracking.gradients  # noqa: F401,E402


@pytest.fixture(autouse=True)
def _isolate_test_state():
    torch.manual_seed(0)
    np.random.seed(0)
    # Reset mutable module globals to their defaults so a test that flips them
    # cannot leak into the next test (test_l1_equiv pins bit-exactness, so a
    # leaked ELEMENTWISE=True would break so3_exp / kinematics comparisons).
    try:
        import instanttrack.rotations as _ref

        _ref.ELEMENTWISE = False
    except Exception:
        pass
    try:
        import mimicore.rotations as _new

        _new.ELEMENTWISE = False
    except Exception:
        pass
    yield

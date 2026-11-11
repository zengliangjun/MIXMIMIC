"""AC-1: DYNAMICS / GRADIENTS registries are populated and fail loudly (G6).

conftest.py imports the dynamics / gradients packages at session start, which
triggers the @register_* decorators — the same population contract assemble.py
honors at runtime. Explicit imports here keep the test self-contained too.
"""

from __future__ import annotations

import pytest

import tasks.tracking.dynamics  # noqa: F401  (populate DYNAMICS)
import tasks.tracking.gradients  # noqa: F401  (populate GRADIENTS)
from mimicore import registry as reg
from tasks.tracking.dynamics.learned_wm import LearnedWorldModelDynamics
from tasks.tracking.dynamics.toy import ToyDynamics
from tasks.tracking.gradients.direct_bptt import DirectBPTT
from tasks.tracking.gradients.perrow_clip_target import PerRowClipThenTarget


def test_dynamics_registry_populated():
    assert {"learned_wm", "toy"} <= set(reg.DYNAMICS)
    # exact_sim is deferred (spec Q1 / §3.2) — must NOT be registered.
    assert "exact_sim" not in reg.DYNAMICS
    assert reg.get_dynamics("learned_wm") is LearnedWorldModelDynamics
    assert reg.get_dynamics("toy") is ToyDynamics


def test_gradients_registry_populated():
    assert {"direct_bptt", "perrow_clip_target"} <= set(reg.GRADIENTS)
    assert reg.get_gradient("direct_bptt") is DirectBPTT
    assert reg.get_gradient("perrow_clip_target") is PerRowClipThenTarget


@pytest.mark.parametrize("name, getter", [
    ("nope", reg.get_dynamics),
    ("nope", reg.get_gradient),
    ("exact_sim", reg.get_dynamics),
    # ppo was deferred in Phase 3 (asserted unregistered here); Phase 10 Batch 2
    # landed it (AC-8), so "ppo" is now a valid gradient — positive registration
    # is guarded by test_ppo_equiv.py::test_ppo_registered_and_selectable.
])
def test_unknown_name_raises_keyerror_with_registered_list(name, getter):
    with pytest.raises(KeyError) as ei:
        getter(name)
    # G6: the message names the registered alternatives — no silent fallback.
    assert "registered:" in str(ei.value)

"""Phase 10 T7 / AC-4: faithful per-algo defaults for the Batch-1 deferred knobs.

Pins the source-default mapping (Q1 = A) so a drift in ``nablamimic`` / ``shac``
config ownership turns red, and guards the unchanged algos: the 5 new Phase-10
keys must remain at their behavior-preserving defaults for supermimic /
instanttrack / blinkmimic (the only permitted difference from pre-Phase-10).
"""

from __future__ import annotations

import pytest

from tasks.tracking.config.g1 import get_preset

NABLAMIMIC = {
    "critic_pre_state": True,
    "term_penalty": (2.0, 0.08, 0.10),
    "reset_sampling": "supermimic",
    "uniform_over": "bins",
    "pi_ref_skip": True,
    "pi_ema": 0.999,
    "actor_ema_warmup": True,
}

SHAC = {
    "critic_pre_state": False,
    "term_penalty": None,
    "reset_sampling": "uniform",
    "uniform_over": "frames",
    "pi_ref_skip": False,
    "pi_ema": 0.0,
    "actor_ema_warmup": False,
}

# Behavior-preserving defaults of the 5 new Phase-10 keys (AlgorithmPreset).
NEW_KEY_DEFAULTS = {
    "critic_pre_state": True,
    "term_penalty": None,
    "reset_sampling": "supermimic",
    "uniform_over": "bins",
    "actor_ema_warmup": False,
}

UNCHANGED = ("supermimic", "instanttrack", "blinkmimic")


def test_nablamimic_phase10_faithful_defaults():
    cfg = get_preset("nablamimic")
    for field, expected in NABLAMIMIC.items():
        assert getattr(cfg, field) == expected, f"nablamimic.{field}: {getattr(cfg, field)!r} != {expected!r}"


def test_shac_phase10_faithful_defaults():
    cfg = get_preset("shac")
    for field, expected in SHAC.items():
        assert getattr(cfg, field) == expected, f"shac.{field}: {getattr(cfg, field)!r} != {expected!r}"


@pytest.mark.parametrize("name", UNCHANGED)
def test_unchanged_algos_phase10_keys_at_defaults(name):
    """The 3 unchanged algos keep every new Phase-10 key at its default — the only
    permitted difference from the pre-Phase-10 projection."""
    cfg = get_preset(name)
    for field, expected in NEW_KEY_DEFAULTS.items():
        assert getattr(cfg, field) == expected, (
            f"{name}.{field}: {getattr(cfg, field)!r} != default {expected!r}"
        )

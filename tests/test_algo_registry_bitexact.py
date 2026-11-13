"""Phase 8 T6: bit-exact guard — projected presets == frozen pre-migration snapshot.

Guards AC-6 / NFR-1: the 5 per-algorithm configs, projected into an
``AlgorithmPreset`` by :func:`registry.assemble_algo`, must equal the pre-Phase-8
frozen snapshot field-for-field — including tuple fields element-wise and the
nested ``env_cfg`` (the effective runtime env config).

The snapshot (``tests/fixtures/algo_registry_baseline.json``) was captured
**before** the migration from the old ``get_preset`` path, with ``env_cfg``
resolved to its effective runtime default. It is a read-only spec input (T1
TR-1.1); this test never reads the current ``PRESETS`` / implementation, so it
cannot be satisfied by circular self-reference — any drift in field ownership or
defaults turns it red.

* TR-6.1: each field of ``assemble_algo(name)`` equals the snapshot (with
  per-field mismatch reporting: field name + expected + actual); tuple fields
  are asserted element-wise.
* TR-6.2: the projected preset passes ``validate()`` and round-trips through
  ``cfg_from_dict(cfg_to_dict(p))`` with no loss.
"""
from __future__ import annotations

import json
import os

import pytest

from mimic.config import (
    cfg_from_dict,
    cfg_to_dict,
    flat_tuple_field_names,
    validate,
)
from tasks.tracking.config.robots import registry

FIXTURE = os.path.join(
    os.path.dirname(__file__), "fixtures", "algo_registry_baseline.json"
)

with open(FIXTURE) as _f:
    SNAPSHOT = json.load(_f)

# Cover every algorithm captured in the frozen snapshot (Phase 9: 5 algos —
# supermimic / instanttrack / blinkmimic / nablamimic / shac). Derived from the
# fixture so a newly-migrated algo is guarded automatically once its baseline is
# captured; this test never reads the implementation, only the frozen snapshot.
ALGOS = sorted(SNAPSHOT)

# Tuple-typed flat AlgorithmPreset fields (the fixture serializes tuples as lists).
# Phase 2: AlgorithmPreset is componentized; enumerate flat tuple fields via the
# routing registry (dataclasses.fields() now returns only component-typed fields).
_TUPLE_FIELDS = flat_tuple_field_names()


# --- TR-6.1: projection equals the frozen snapshot, field by field ---
@pytest.mark.parametrize("name", ALGOS)
def test_projection_matches_frozen_snapshot(name):
    preset = registry.assemble_algo(name)
    projected = cfg_to_dict(preset)
    ref = SNAPSHOT[name]
    only_proj = set(projected) - set(ref)
    only_ref = set(ref) - set(projected)
    assert not only_proj and not only_ref, (
        f"{name}: key set differs from snapshot — "
        f"only-in-projection={sorted(only_proj)} only-in-snapshot={sorted(only_ref)}"
    )
    mismatches = [
        (k, ref[k], projected[k])
        for k in sorted(ref)
        if projected[k] != ref[k]
    ]
    assert not mismatches, (
        f"{name}: {len(mismatches)} field(s) differ from the frozen snapshot:\n"
        + "\n".join(
            f"  {k!r}: expected={exp!r} got={got!r}" for k, exp, got in mismatches
        )
    )


@pytest.mark.parametrize("name", ALGOS)
def test_tuple_fields_match_element_wise(name):
    # Explicit element-wise assertion for the tuple knobs (wm_hidden / enc_hidden
    # / dec_hidden): the dict comparison above already covers them as lists, but
    # this pins the contract that no tuple element silently drifts.
    preset = registry.assemble_algo(name)
    ref = SNAPSHOT[name]
    # Phase 2: iterate the flat tuple field names directly (the preset is
    # componentized, so dataclasses.fields(preset) no longer enumerates them).
    for fname in _TUPLE_FIELDS:
        actual = getattr(preset, fname)
        if actual is None or ref[fname] is None:
            # Optional tuple knobs (e.g. Phase 10 term_penalty) may be None on
            # both sides; element-wise list() would crash on None.
            assert actual == ref[fname], (
                f"{name}.{fname}: expected {ref[fname]!r} got {actual!r}"
            )
            continue
        actual = list(actual)
        assert actual == ref[fname], (
            f"{name}.{fname}: expected {ref[fname]!r} got {actual!r}"
        )


# --- TR-6.2: projected preset validates and round-trips losslessly ---
@pytest.mark.parametrize("name", ALGOS)
def test_projection_passes_validate_and_roundtrips(name):
    preset = registry.assemble_algo(name)
    validate(preset)  # must not raise
    roundtrip = cfg_from_dict(cfg_to_dict(preset))
    assert roundtrip == preset, (
        f"{name}: cfg_from_dict(cfg_to_dict(preset)) != preset "
        "(env_cfg nested round-trip lost information)"
    )

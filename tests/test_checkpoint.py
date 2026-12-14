"""Phase 2 (AC-1/2/3/4/6/7): checkpoint save / resume / eval pipeline (eager, CPU).

Validates the state-consistency contract that makes training reproducible, resumable
and evaluable. Runs on eager/CPU with a tiny config + ``run_dir`` under ``tmp_path``
so it is deterministic and never touches the real filesystem outside the test.

Skipped per spec §6 (redundant / stdlib-deterministic): atomic-write correctness,
per-key state_dict comparison (``torch.equal`` whole-net covers it), args.json schema,
train_log.csv column format, and end-to-end curve alignment.
"""

from __future__ import annotations

import json

import pytest
import torch

from mimic.assemble import build_runner
from mimic.config import cfg_from_dict
from tasks.tracking.config.g1 import get_preset
from mimic.rl.checkpoint import (
    assert_resume_compatible,
    load_checkpoint,
    load_into_runner,
)

DEV = "cpu"
TINY = dict(
    num_envs=4, iterations=2, wm_only_iters=0, log_every=1,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=16, buffer_steps=128,
)


def _train(tmp_path, **extra):
    ov = dict(TINY)
    ov.update(run_dir=str(tmp_path), ckpt_every=2, ckpt_light=True)
    ov.update(extra)
    r = build_runner(preset_name="supermimic", backend="eager", device=DEV, overrides=ov)
    return r, r.train()


def test_save_then_load_roundtrip_weights_and_counters(tmp_path):
    # AC-1 / AC-4 / AC-7: training writes last.pt + args.json + train_log.csv, and a
    # fresh runner loaded from the ckpt has bit-identical weights + matching counters.
    r1, rc = _train(tmp_path)
    assert rc == 0
    last = tmp_path / "last.pt"
    assert last.exists()
    assert (tmp_path / "args.json").exists()
    assert (tmp_path / "train_log.csv").exists()
    assert any(f.name.startswith("ckpt_") for f in tmp_path.iterdir())  # ckpt_light

    ck = load_checkpoint(str(last), map_location=DEV)
    assert ck["iteration"] == 2
    assert ck["sim_steps"] == r1.sim_steps
    assert ck["pi_avg"] is None      # pi_ema not ported
    assert ck["ctrl"] is None        # eprobe not ported
    # AC-4: ck["args"] is a serialized AlgorithmPreset that roundtrips to the preset
    assert cfg_from_dict(ck["args"]) == get_preset("supermimic").with_overrides(**TINY, run_dir=str(tmp_path),
                                                                                  ckpt_every=2, ckpt_light=True)
    args = json.loads((tmp_path / "args.json").read_text())
    assert tuple(args["wm_hidden"]) == (2048, 2048, 2048)  # tuple -> list in json

    r2 = build_runner(preset_name="supermimic", backend="eager", device=DEV, overrides=dict(TINY))
    it, sim, _wall = load_into_runner(r2, ck, map_location=DEV)
    assert it == 2 and sim == r1.sim_steps
    for net in ("wm", "pi", "critic"):
        a, b = getattr(r1, net).state_dict(), getattr(r2, net).state_dict()
        assert set(a) == set(b), (net, set(a) ^ set(b))
        for k in a:
            assert torch.equal(a[k].cpu(), b[k].cpu()), (net, k)


def test_resume_iteration_numbering_is_continuous(tmp_path, capsys):
    # AC-2: resuming from last.pt continues the global iteration counter (no replay
    # of 0..N-1); warm restart — buffer / RNG start fresh but numbering is continuous.
    _train(tmp_path)
    capsys.readouterr()  # discard the phase-1 training output
    last = str(tmp_path / "last.pt")
    ov = dict(TINY)
    ov.update(resume=last)
    r = build_runner(preset_name="supermimic", backend="eager", device=DEV, overrides=ov)
    assert r.start_it == 2
    rc = r.train()
    out = capsys.readouterr().out
    assert rc == 0
    assert "Learning iteration 3/4" in out and "Learning iteration 4/4" in out
    assert "Learning iteration 1/" not in out and "Learning iteration 2/" not in out


def test_play_ckpt_runs_eval(tmp_path, capsys):
    # AC-3: --play --ckpt loads the policy and runs evaluation emitting a finite
    # normalized return.
    _train(tmp_path)
    last = str(tmp_path / "last.pt")
    ov = dict(num_envs=4, wm_only_iters=0, play=True, ckpt=last)
    r = build_runner(preset_name="supermimic", backend="eager", device=DEV, overrides=ov)
    rc = r.evaluate(2)
    out = capsys.readouterr().out
    assert rc == 0
    assert "eval:" in out and "ep_ret_norm" in out


def test_resume_structure_conflict_rejected(tmp_path):
    # AC-6 (G6): resuming a checkpoint whose serialized net widths / backend differ
    # from the current config raises at startup instead of silently mis-loading.
    _train(tmp_path)
    ck = load_checkpoint(str(tmp_path / "last.pt"), map_location=DEV)
    bad_args = dict(ck["args"])
    bad_args["wm_hidden"] = [128, 128]   # tamper to a different architecture
    ck["args"] = bad_args
    base = get_preset("supermimic").with_overrides(**TINY)  # default widths (2048,...)
    with pytest.raises(ValueError, match="structure mismatch"):
        assert_resume_compatible(base, ck)


def test_no_run_dir_writes_nothing(tmp_path):
    # AC-7 backward-compat: with run_dir unset the runner does no disk IO at all.
    before = set(tmp_path.iterdir())
    r = build_runner(preset_name="supermimic", backend="eager", device=DEV, overrides=dict(TINY))
    assert r.train() == 0
    assert set(tmp_path.iterdir()) == before

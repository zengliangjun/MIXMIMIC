"""AC-6: ``--dynamics`` / ``--gradient`` CLI flags are parsed, admitted to the
overrides whitelist, and reach ``build_runner`` — not silently dropped.

``build_runner`` is monkeypatched so no runner is constructed / no training runs;
the test only guards the argparse → overrides-set → build_runner plumbing (which
test_train_smoke / test_validate do not exercise, since they call build_runner
and validate() directly). Unknown *values* are still rejected by validate()
(test_validate.py); here we guard that the flags themselves aren't dropped.
"""

from __future__ import annotations

from mimic import train as train_mod


class _StubRunner:
    def train(self):
        return 0


def _capture(captured):
    def _fake_build_runner(preset_name, robot=None, task=None, backend=None,
                           device=None, overrides=None):
        captured["preset"] = preset_name
        captured["overrides"] = dict(overrides or {})
        return _StubRunner()
    return _fake_build_runner


def test_cli_dynamics_gradient_flags_reach_overrides(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr("mimic.assemble.build_runner", _capture(captured))
    rc = train_mod.main([
        "--preset", "nablamimic", "--dynamics", "toy", "--gradient", "direct_bptt",
        "--iterations", "1",
    ])
    assert rc == 0
    assert captured["preset"] == "nablamimic"
    ov = captured["overrides"]
    assert ov.get("dynamics") == "toy"
    assert ov.get("gradient") == "direct_bptt"
    assert ov.get("iterations") == 1


def test_cli_unset_flags_do_not_leak_into_overrides(monkeypatch):
    # Flags left at argparse default (None) must stay out of overrides, so the
    # preset's own dynamics/gradient are preserved (no silent override).
    captured: dict = {}
    monkeypatch.setattr("mimic.assemble.build_runner", _capture(captured))
    rc = train_mod.main(["--preset", "shac", "--iterations", "1"])
    assert rc == 0
    ov = captured["overrides"]
    assert "dynamics" not in ov
    assert "gradient" not in ov


def test_cli_derives_instance_run_dir(monkeypatch):
    # No --run_dir / --log_dir: the CLI derives runs/<task>/<robot>/<preset>/<stamp>
    # so a bare invocation still gets checkpoints + <run_dir>/tensorboard.
    captured: dict = {}
    monkeypatch.setattr("mimic.assemble.build_runner", _capture(captured))
    rc = train_mod.main(["--preset", "shac", "--iterations", "1"])
    assert rc == 0
    run_dir = captured["overrides"]["run_dir"]
    assert run_dir.startswith("runs/tracking/g1/shac/")
    assert len(run_dir.split("/")) == 5
    assert "log_dir" not in captured["overrides"]


def test_cli_resume_defaults_run_dir_to_checkpoint_parent(monkeypatch, tmp_path):
    captured: dict = {}
    monkeypatch.setattr("mimic.assemble.build_runner", _capture(captured))
    ckpt = tmp_path / "my_run" / "last.pt"
    rc = train_mod.main(["--preset", "shac", "--resume", str(ckpt), "--iterations", "1"])
    assert rc == 0
    assert captured["overrides"]["run_dir"] == str(tmp_path / "my_run")


def test_cli_play_writes_no_run_dir(monkeypatch):
    captured: dict = {}
    monkeypatch.setattr("mimic.assemble.build_runner", _capture(captured))
    rc = train_mod.main(["--preset", "shac", "--play"])
    assert rc == 0
    assert captured["overrides"]["play"] is True
    assert "run_dir" not in captured["overrides"]

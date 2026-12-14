"""Logging surface: TensorBoard scalars + mjlab env extras draining."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from mimic.rl.logging import SummaryWriter, TrainLogger

pytestmark = pytest.mark.skipif(SummaryWriter is None, reason="tensorboard not installed")


def test_train_logger_writes_hierarchical_scalars(tmp_path, capsys):
    log = TrainLogger(run_name="unit", run_dir=str(tmp_path), total_it=10)
    log.log(
        3,
        algo={"Loss/wm": 1.5, "Algo/lr": 2e-4},
        train={"Train/sim_reward": 0.5},
        env={"Episode_Reward/pose": 0.1, "Metrics/error_vel_xy": 0.2},
        perf={"sim_steps": 100, "iteration_s": 1.0, "elapsed_s": 5.0, "eta_s": 7.0,
              "wall_h": 0.01, "fps": 100.0},
    )
    log.close()

    assert "Learning iteration 3/10" in capsys.readouterr().out
    event_dir = tmp_path / "tensorboard"
    assert list(event_dir.glob("events.out.tfevents.*"))
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(event_dir))
    ea.Reload()
    tags = set(ea.Tags()["scalars"])
    assert {"Loss/wm", "Algo/lr", "Train/sim_reward", "Episode_Reward/pose",
            "Metrics/error_vel_xy", "Perf/fps", "Perf/sim_steps"} <= tags


def test_log_dir_overrides_run_dir(tmp_path):
    log = TrainLogger(run_dir=str(tmp_path / "run"), log_dir=str(tmp_path / "tb"))
    log.log(1, algo={"Loss/wm": 1.0}, train={}, perf={"sim_steps": 1})
    log.close()
    assert list((tmp_path / "tb").glob("events.out.tfevents.*"))
    assert not (tmp_path / "run" / "tensorboard").exists()


def test_velocity_env_log_drains_mjlab_extras():
    from tasks.velocity.runtime import VelocitySim

    class Scene(dict):
        pass

    robot = SimpleNamespace(data=SimpleNamespace(
        root_link_lin_vel_b=torch.tensor([[1.0, 2.0, 0.0], [3.0, 4.0, 0.0]]),
        root_link_ang_vel_b=torch.tensor([[0.0, 0.0, 6.0], [0.0, 0.0, 8.0]]),
    ))
    scene = Scene(robot=robot)
    scene.env_origins = torch.zeros(2, 3)
    env = SimpleNamespace(
        scene=scene,
        num_envs=2,
        episode_length_buf=torch.zeros(2, dtype=torch.long),
        command_manager=SimpleNamespace(get_command=lambda name: torch.tensor([[0.2, -0.4, 0.6]] * 2)),
    )
    sim = VelocitySim(env, SimpleNamespace(num_joints=3), SimpleNamespace(dim=4), "cpu", obs_dim=8)

    sim._accumulate_extras({"log": {"Episode_Reward/pose": torch.tensor(0.5),
                                    "Episode_Termination/fell": 2.0}})
    sim._accumulate_extras({"log": {"Episode_Reward/pose": torch.tensor(1.5)}})
    sim._accumulate_sim_stats()
    log = sim.pop_env_log()

    assert log["Episode_Reward/pose"] == pytest.approx(1.0)
    assert log["Episode_Termination/fell"] == pytest.approx(2.0)
    assert log["Command/vx"] == pytest.approx(0.2)
    assert log["Robot/lin_vel_x"] == pytest.approx(2.0)
    assert log["Robot/ang_vel_z"] == pytest.approx(7.0)
    assert sim.pop_env_log() == {}

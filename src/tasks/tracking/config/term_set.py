"""Layer-1 tracking env config: the dual-state term set + mjlab scene/sim builders.

``make_base_env_cfg`` wires the pure term functions in :mod:`tasks.tracking.mdp`
into mjlab ``ManagerTermBaseCfg`` objects (which expose ``.func`` / ``.params``),
so :func:`mimicore.mdp_eval.eval_terms` dispatches them uniformly. The resulting
:class:`TermSet` is held by :class:`tasks.tracking.rl.env.TrackingSim` and by the
imagined-rollout path — both call the same pure functions, which is the dual-state
contract (``docs/02_module_spec.md`` §4).

The scene/sim builders are copied verbatim from instantTrack ``env.py`` so the
simulator is numerically identical to the reference; only the reward/termination/
observation *labelling* is rerouted through ``eval_terms``.
"""

from __future__ import annotations

from dataclasses import dataclass

from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.terrains import TerrainEntityCfg

from mimicore.motion import CONTROL_DT
from mimicore.robot import RobotSpec
from tasks.tracking.mdp import observations as O
from tasks.tracking.mdp import rewards as R
from tasks.tracking.mdp import terminations as T
from tasks.tracking.mdp.rewards import RewardCfg, reward_weights

@dataclass
class TerminationsCfg:
    """Termination thresholds.

    Defaults equal the instantTrack ``mdp.RewardCfg`` thresholds (0.25 / 0.8).
    Phase 7 (T5) extracted these off ``RewardCfg`` so termination config is a
    separate component; both reward paths read ``TerminationsCfg`` exclusively.
    """

    term_height: float = 0.25
    """Pelvis height below which the episode terminates (m)."""
    term_tilt: float = 0.8
    """Cosine of the max allowed tilt; below this the episode terminates."""


DECIMATION = 4  # 4 physics substeps of 5 ms per 50 Hz control step
PHYSICS_DT = CONTROL_DT / DECIMATION


@dataclass
class TermSet:
    """The dual-state term definitions + aggregate weights for one env instance.

    Each dict maps a term name to an mjlab term cfg exposing ``.func`` / ``.params``.
    ``reward_weights`` folds per-step ``CONTROL_DT`` into the penalty weights so
    ``aggregate_reward(eval_terms(rewards, ...), reward_weights)`` equals the
    reference simulator's per-step reward (per-term bit-exact, aggregate fp32).
    """

    rewards: dict
    observations: dict
    terminations: dict
    reward_weights: dict
    cfg: RewardCfg
    tcfg: TerminationsCfg


def make_scene_cfg(robot: RobotSpec, num_envs: int) -> SceneCfg:
    return SceneCfg(
        num_envs=num_envs,
        env_spacing=0.0,
        terrain=TerrainEntityCfg(terrain_type="plane"),
        entities={"robot": robot.robot_cfg()},
    )


def make_sim(robot: RobotSpec) -> SimulationCfg:
    return SimulationCfg(
        njmax=robot.njmax,
        nconmax=robot.nconmax,
        mujoco=MujocoCfg(
            timestep=PHYSICS_DT,
            integrator="implicitfast",
            cone="pyramidal",
            solver="newton",
            iterations=100,
            ls_iterations=50,
            tolerance=1e-6,
            ccd_iterations=35,
        ),
    )


def make_base_env_cfg(kin, default_q, cfg: RewardCfg | None = None,
                      tcfg: TerminationsCfg | None = None) -> TermSet:
    """Build the full reward / observation / termination term set for tracking.

    ``kin`` (a :class:`mimicore.kinematics.Kinematics`) and ``default_q`` are the
    runtime objects the term params close over; ``cfg`` supplies the reward stds /
    weights and ``tcfg`` the termination thresholds (defaults: the SuperMimic paper
    baseline, copied verbatim from instantTrack).
    """
    cfg = cfg if cfg is not None else RewardCfg()
    if tcfg is None:
        tcfg = TerminationsCfg()
    # Reward terms: the keys/values reproduce MDP.reward(..., terms=True) exactly.
    # ``track`` already carries CONTROL_DT; ``action_rate`` / ``joint_limit`` are raw
    # (their weights get CONTROL_DT folded in by reward_weights). e_* are logged
    # diagnostics (weight 0 in the aggregate).
    rewards = {
        "track": RewardTermCfg(func=R.track, params={"kin": kin, "cfg": cfg}, weight=1.0),
        "e_body_pos": RewardTermCfg(func=R.e_body_pos, params={"kin": kin}, weight=0.0),
        "e_body_ori": RewardTermCfg(func=R.e_body_ori, params={"kin": kin}, weight=0.0),
        "e_root_pos": RewardTermCfg(func=R.e_root_pos, params={"kin": kin}, weight=0.0),
        "action_rate": RewardTermCfg(func=R.action_rate, params={}, weight=cfg.w_action_rate),
        "joint_limit": RewardTermCfg(func=R.joint_limit, params={"kin": kin, "cfg": cfg}, weight=cfg.w_joint_limit),
    }
    # Observation terms: order matches MDP.obs exactly (see O.OBS_TERMS).
    observations = {
        "joint_pos_rel": ObservationTermCfg(func=O.joint_pos_rel, params={"default_q": default_q}),
        "joint_vel": ObservationTermCfg(func=O.joint_vel, params={}),
        "ang_vel_body": ObservationTermCfg(func=O.ang_vel_body, params={}),
        "gravity_body": ObservationTermCfg(func=O.gravity_body, params={}),
        "prev_action": ObservationTermCfg(func=O.prev_action, params={}),
        "root_ori_6d": ObservationTermCfg(func=O.root_ori_6d, params={}),
    }
    terminations = {
        "bad_pose": TerminationTermCfg(func=T.bad_pose, params={"tcfg": tcfg}),
        "soft": TerminationTermCfg(func=T.soft, params={"tcfg": tcfg}),
    }
    return TermSet(
        rewards=rewards,
        observations=observations,
        terminations=terminations,
        reward_weights=reward_weights(cfg),
        cfg=cfg,
        tcfg=tcfg,
    )

"""Layer-3 env component config: a declarative, composable, serializable env config.

Mirrors the Isaac Lab ``env_cfg.py`` pattern (a top-level config composing per-
component configs) for the G1 tracking task. :class:`TrackingEnvCfg` groups:

* ``rewards``      — :class:`tasks.tracking.mdp.rewards.RewardCfg` (reused)
* ``terminations`` — :class:`TerminationsCfg` (termination thresholds; the single
  source for ``bad_pose`` / ``soft`` on both reward paths — extracted off
  ``RewardCfg`` in T5)
* ``observations`` — :class:`ObservationsCfg` (obs history length + noise; T6 wires
  ``hist`` → ``mdp.obs_cfg.hist`` read by the runner, ``noise`` → ``spec.sensing``
  driving both MDP and ObsPipeline)
* ``events``       — :class:`EventsCfg` (reset-bin EMA factors; currently literals in env.py)
* ``commands``     — :class:`CommandsCfg` (reference-motion library + goal window;
  ``wm_window`` moved to the per-algorithm ``WMCfg`` in Phase 8)
* ``action``       — :class:`ActionCfg` (action offset/scale; canonicalized in RobotSpec,
  carried here for inspectability — toggle threading deferred, Q2)
* ``scene``        — :class:`SceneCfg` (serializable scene knobs; mjlab SceneCfg still
  built by ``tracking_env_cfg.make_scene_cfg`` from these)

Every component default equals the current hardcoded behavior byte-for-byte, so the
default :class:`TrackingEnvCfg` is bit-exact identical to the pre-Phase-7 runtime
(guarded by ``test_scalar_alignment`` / ``test_term_duality``). ``g1_spec`` is imported
lazily (inside :func:`make_default_env_cfg`) so this module stays importable without the
G1 data dir resolved.

Serialization (:func:`env_cfg_to_dict` / :func:`env_cfg_from_dict`) is json-safe
(tuples become lists, nested dataclasses recurse), forward-compatible (missing fields
fall back to defaults, unknown keys are ignored) — matching
``mimic.config.cfg_from_dict``'s strategy so a checkpoint's ``env_cfg`` round-trips.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from typing import Any

from mimicore.sensing import SensingCfg
from tasks.tracking.config.g1.motion_cfg import MotionCfg
from tasks.tracking.mdp.rewards import RewardCfg


# --------------------------------------------------------------------------- #
# Component configs
# --------------------------------------------------------------------------- #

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


@dataclass
class ObservationsCfg:
    """Observation history + sensing noise (single source for both obs paths).

    ``hist`` defaults to the current ``AlgorithmPreset.hist`` (10); ``noise``
    defaults to ``SensingCfg()`` (SuperMimic paper Table A.1). T6 wiring:

    * ``hist`` → exposed on ``mdp.obs_cfg.hist``; the runner reads it for
      ``self.Hh`` (sim obs-history buffer + imagined Policy / sample_starts /
      eprobe). When ``env_cfg`` is ``None`` the legacy ``AlgorithmPreset.hist``
      is folded in here (backward-compat); a provided ``env_cfg`` always wins.
    * ``noise`` → drives ``spec.sensing``, which both ``MDP.obs_noise`` (imagined
      path) and ``ObsPipeline`` (sim path) consume.

    ``AlgorithmPreset.hist`` stays as a backward-compatible alias.
    """

    hist: int = 10
    noise: SensingCfg = field(default_factory=SensingCfg)


@dataclass
class EventsCfg:
    """Reset-bin event parameters.

    Defaults equal the literals currently in ``rl/env.py`` (``bin_ema`` calls):
    ``bin_G`` EMA uses ``old=0.8``, ``bin_fail`` EMA uses ``old=0.9``. Toggle
    threading into ``TrackingSim`` is deferred.
    """

    bin_ema_g: float = 0.8
    bin_ema_fail: float = 0.9


@dataclass
class CommandsCfg:
    """Reference-motion library command + goal window.

    Defaults equal the current ``MotionCfg()`` plus ``AlgorithmPreset.goal_frames``
    (10). ``wm_window`` moved to the per-algorithm ``WMCfg`` in Phase 8 (it is
    consumed only on the WM rollout path); the flat ``AlgorithmPreset.wm_window``
    is projected from there.
    """

    motion: MotionCfg = field(default_factory=MotionCfg)
    goal_frames: int = 10


@dataclass
class ActionCfg:
    """Action offset / scale.

    Canonical source: ``RobotSpec`` (populated from ``g1_spec.SPEC``). Per Q2 this
    container carries the current default values for inspectability/serialization;
    the live runtime still reads ``RobotSpec.action_scale`` /
    ``RobotSpec.default_joint_pos``. Toggle threading is deferred to avoid touching
    the robot spec. Empty when constructed directly; :func:`make_default_env_cfg`
    populates it from ``g1_spec.SPEC``.
    """

    action_scale: dict[str, float] = field(default_factory=dict)
    default_joint_pos: dict[str, float] = field(default_factory=dict)


@dataclass
class SceneCfg:
    """Serializable scene knobs.

    Defaults equal ``tracking_env_cfg.make_scene_cfg``'s literals
    (``env_spacing=0.0``, terrain ``plane``) and ``AlgorithmPreset.num_envs``
    (4096). The mjlab ``SceneCfg`` object is still built by ``make_scene_cfg``
    from a ``RobotSpec``; these are the inspectable/overridable knobs.
    """

    num_envs: int = 4096
    env_spacing: float = 0.0
    terrain_type: str = "plane"


@dataclass
class TrackingEnvCfg:
    """Top-level G1 tracking env config: one component per env concern."""

    rewards: RewardCfg = field(default_factory=RewardCfg)
    terminations: TerminationsCfg = field(default_factory=TerminationsCfg)
    observations: ObservationsCfg = field(default_factory=ObservationsCfg)
    events: EventsCfg = field(default_factory=EventsCfg)
    commands: CommandsCfg = field(default_factory=CommandsCfg)
    action: ActionCfg = field(default_factory=ActionCfg)
    scene: SceneCfg = field(default_factory=SceneCfg)


def make_default_env_cfg() -> TrackingEnvCfg:
    """Return a :class:`TrackingEnvCfg` whose every component equals current behavior.

    Imports ``g1_spec`` lazily (only the action component needs the robot spec
    constants), so this module can be imported without the G1 data dir resolved.
    """
    from tasks.tracking.config.robots.g1.assets.g1_spec import SPEC

    return TrackingEnvCfg(
        rewards=RewardCfg(),
        terminations=TerminationsCfg(),
        observations=ObservationsCfg(),
        events=EventsCfg(),
        commands=CommandsCfg(),
        action=ActionCfg(
            action_scale=dict(SPEC.action_scale),
            default_joint_pos=dict(SPEC.default_joint_pos),
        ),
        scene=SceneCfg(),
    )


# --------------------------------------------------------------------------- #
# Serialization (json-safe, nested, forward-compatible)
# --------------------------------------------------------------------------- #

def _is_dataclass_instance(v: Any) -> bool:
    return dataclasses.is_dataclass(v) and not isinstance(v, type)


def _to_jsonable(v: Any) -> Any:
    if _is_dataclass_instance(v):
        return {f.name: _to_jsonable(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if isinstance(v, tuple):
        return [_to_jsonable(x) for x in v]
    if isinstance(v, list):
        return [_to_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: _to_jsonable(x) for k, x in v.items()}
    return v


def _resolve_type(hint: Any) -> Any:
    """Return the concrete dataclass type to recurse into, or None if primitive."""
    origin = typing.get_origin(hint)
    if origin in (typing.Union, types.UnionType):
        # Optional[X] / X | None (PEP 604): pick the dataclass member if present.
        for arg in typing.get_args(hint):
            if arg is type(None):
                continue
            if dataclasses.is_dataclass(arg):
                return arg
        return None
    if dataclasses.is_dataclass(hint):
        return hint
    return None


def _from_dict(cls: type, d: Any) -> Any:
    """Build a dataclass instance from a json-safe dict (forward-compatible)."""
    if d is None:
        return None
    hints = typing.get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in d:
            continue  # missing -> dataclass default
        val = d[f.name]
        ftype = hints.get(f.name, f.type)
        origin = typing.get_origin(ftype)
        nested = _resolve_type(ftype)
        if nested is not None and isinstance(val, dict):
            val = _from_dict(nested, val)
        elif origin is tuple and isinstance(val, list):
            val = tuple(val)
        elif origin in (list,) and isinstance(val, list):
            # list of dataclass? recurse each element if its type is a dataclass
            args = typing.get_args(ftype)
            if args and dataclasses.is_dataclass(args[0]) and val and isinstance(val[0], dict):
                val = [_from_dict(args[0], x) for x in val]
        kwargs[f.name] = val
    return cls(**kwargs)


def env_cfg_to_dict(cfg: TrackingEnvCfg) -> dict:
    """Serialize a TrackingEnvCfg to a json-safe dict (tuples -> lists)."""
    return _to_jsonable(cfg)


def env_cfg_from_dict(d: dict) -> TrackingEnvCfg:
    """Inverse of :func:`env_cfg_to_dict`.

    Missing fields fall back to dataclass defaults; unknown keys are ignored
    (forward-compatible, matching ``mimic.config.cfg_from_dict``).
    """
    if d is None:
        return make_default_env_cfg()
    return _from_dict(TrackingEnvCfg, d)

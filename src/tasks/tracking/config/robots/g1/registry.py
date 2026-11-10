"""Self-written lightweight algorithm-config registry (Phase 8).

gym.register-style entry-point assembly WITHOUT the gymnasium dependency (the
MIXMIMIC src tree imports gymnasium zero times; Phase 7 rule: no new deps).

Design
------
Each algorithm registers 5 config entry-points (strings of the form
``"module.path:AttrName"``) plus identity metadata::

    register_algo("supermimic",
                  g1_cfg="...g1_cfg:G1RobotCfg",
                  env_cfg="...supermimic.env_cfg:make_env_cfg",
                  wm_cfg="...supermimic.wm_cfg:SuperMimicWMCfg",
                  envrl_cfg="...supermimic.envrl_cfg:SuperMimicEnvRLCfg",
                  wmrl_cfg="...supermimic.wmrl_cfg:SuperMimicWMRLCfg")

``load_algo_configs(name)`` lazily imports the algorithm subpackages (which
trigger ``register_algo`` at import time, same pattern as the dynamics / gradient
registries in ``mimic.config``), resolves each entry-point, instantiates it, and
returns an :class:`AlgoBundle`. ``assemble_algo`` (T3) projects that bundle into
an :class:`AlgorithmPreset` via :mod:`adapter`.

Fail-loud (spec G6 / NFR-5): unknown names raise ``KeyError``; a malformed or
unresolvable entry-point raises ``ImportError``/``ValueError`` with the algo name
and entry-point in the message. No silent fallback.

NOTE: this module does NOT import the algorithm subpackages at top level — that
would create a cycle (registry -> algo -> registry). Registration is triggered
lazily inside :func:`_ensure_registered`.
"""
from __future__ import annotations

import dataclasses
import importlib
from typing import Any


@dataclasses.dataclass
class AlgoEntry:
    """A registered algorithm's 5 config entry-points + identity metadata."""

    g1_cfg: Any
    env_cfg: Any
    wm_cfg: Any
    envrl_cfg: Any
    wmrl_cfg: Any
    task: str = "tracking"
    robot: str = "g1"
    dynamics: str = "learned_wm"
    gradient: str = "direct_bptt"


@dataclasses.dataclass
class AlgoBundle:
    """The 5 instantiated config objects + identity for one algorithm."""

    name: str
    g1: Any
    env: Any
    wm: Any
    envrl: Any
    wmrl: Any
    task: str
    robot: str
    dynamics: str
    gradient: str


_REGISTRY: dict[str, AlgoEntry] = {}
_REGISTERED: bool = False

# Algorithm subpackages whose import triggers register_algo(...).
_ALGO_PACKAGES = ("supermimic", "instanttrack", "blinkmimic", "nablamimic", "shac")


def register_algo(
    name: str,
    *,
    g1_cfg: Any,
    env_cfg: Any,
    wm_cfg: Any,
    envrl_cfg: Any,
    wmrl_cfg: Any,
    task: str = "tracking",
    robot: str = "g1",
    dynamics: str = "learned_wm",
    gradient: str = "direct_bptt",
) -> None:
    """Register an algorithm's 5 config entry-points (idempotent overwrite)."""
    _REGISTRY[name] = AlgoEntry(
        g1_cfg=g1_cfg,
        env_cfg=env_cfg,
        wm_cfg=wm_cfg,
        envrl_cfg=envrl_cfg,
        wmrl_cfg=wmrl_cfg,
        task=task,
        robot=robot,
        dynamics=dynamics,
        gradient=gradient,
    )


def _ensure_registered() -> None:
    """Import every algorithm subpackage so its register_algo(...) runs.

    Lazy (called inside load/list, never at module import) to avoid the
    registry -> algo -> registry cycle.
    """
    global _REGISTERED
    if _REGISTERED:
        return
    for pkg in _ALGO_PACKAGES:
        importlib.import_module(f"tasks.tracking.config.robots.g1.{pkg}")
    _REGISTERED = True


def _resolve(ref: Any, name: str, slot: str) -> Any:
    """Resolve an entry-point: pass through objects, or parse ``"module:Attr"``."""
    if not isinstance(ref, str):
        return ref
    mod_name, sep, attr = ref.partition(":")
    if not sep or not attr:
        raise ValueError(
            f"algo {name!r} {slot}: entry-point must be 'module:Attr', got {ref!r}"
        )
    try:
        mod = importlib.import_module(mod_name)
    except ImportError as e:
        raise ImportError(
            f"algo {name!r} {slot}: cannot import entry-point module {mod_name!r} "
            f"({ref!r})"
        ) from e
    try:
        return getattr(mod, attr)
    except AttributeError as e:
        raise ImportError(
            f"algo {name!r} {slot}: entry-point {ref!r}: module {mod_name!r} "
            f"has no attribute {attr!r}"
        ) from e


def _instantiate(obj: Any) -> Any:
    """Instantiate a class, call a factory, or pass through an instance."""
    if isinstance(obj, type):
        return obj()
    if callable(obj):
        return obj()
    return obj


def load_algo_configs(name: str) -> AlgoBundle:
    """Lazily load + instantiate the 5 config objects for ``name``.

    Raises ``KeyError`` for unknown names; ``ImportError``/``ValueError`` for
    bad entry-points (fail-loud, no silent fallback).
    """
    _ensure_registered()
    if name not in _REGISTRY:
        raise KeyError(
            f"unknown algo {name!r}; registered: {sorted(_REGISTRY)}"
        )
    e = _REGISTRY[name]
    return AlgoBundle(
        name=name,
        g1=_instantiate(_resolve(e.g1_cfg, name, "g1_cfg")),
        env=_instantiate(_resolve(e.env_cfg, name, "env_cfg")),
        wm=_instantiate(_resolve(e.wm_cfg, name, "wm_cfg")),
        envrl=_instantiate(_resolve(e.envrl_cfg, name, "envrl_cfg")),
        wmrl=_instantiate(_resolve(e.wmrl_cfg, name, "wmrl_cfg")),
        task=e.task,
        robot=e.robot,
        dynamics=e.dynamics,
        gradient=e.gradient,
    )


def assemble_algo(name: str):
    """Load the 5 configs for ``name`` and project them into an AlgorithmPreset.

    Convenience wrapper: :func:`load_algo_configs` + :func:`adapter.project_to_preset`.
    Returns a fresh preset (a copy); validation is left to the caller so a CLI
    override can still be layered via ``with_overrides`` before ``validate()``.
    """
    from .adapter import project_to_preset

    b = load_algo_configs(name)
    return project_to_preset(
        b.g1,
        b.env,
        b.wm,
        b.envrl,
        b.wmrl,
        task=b.task,
        robot=b.robot,
        dynamics=b.dynamics,
        gradient=b.gradient,
    )


def list_algos() -> list[str]:
    """Return the sorted list of registered algorithm names."""
    _ensure_registered()
    return sorted(_REGISTRY)

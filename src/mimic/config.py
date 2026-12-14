"""Layer-4 config: :class:`AlgorithmPreset` + validation.

A preset selects the L2 axes (dynamics / gradient) and the L3 backend, carries all
numeric hyperparameters, and may override individual term weights via
``term_overrides``. Defaults reproduce the SuperMimic paper baseline (= instantTrack
with no flags), copied verbatim from ``instantTrack/train.py`` argparse — never
fabricated. Spec G6: every critical field has an explicit default; missing values
raise rather than silently falling back.

Phase 2 component split: ``AlgorithmPreset`` no longer declares ~97 flat fields.
It is composed of typed sub-configs (see :mod:`mimic.config_components`) grouped
by concern — ``selection`` / ``rollout`` / ``update_loop`` / ``optimizer`` /
``lr_schedule`` / ``action_target`` / ``critic`` / ``network`` / ``env_reward`` /
``systems`` / ``eprobe`` / ``perf_sched`` / ``logging`` / ``checkpoint`` / ``eval``
— plus the top-level keepers ``env_cfg`` (structural :class:`mimic.env_config.EnvConfig`) and the
deprecated ``term_overrides`` alias.

The flat attribute surface is preserved as a backward-compatible projection so the
~90 flat reads in ``runner.py`` / ``gradients`` / ``checkpoint`` keep working during
the migration window:

* ``cfg.lr`` ⇄ ``cfg.optimizer.lr`` (routed by :meth:`AlgorithmPreset.__getattr__`
  / :meth:`__setattr__`).
* ``AlgorithmPreset(lr=1e-4)`` and ``with_overrides(lr=1e-4)`` still accept flat
  kwargs (routed into the owning component by :meth:`AlgorithmPreset.__init__`).
* :func:`cfg_to_dict` still emits the **flat** dict (97 keys + ``env_cfg``) so
  checkpoints / ``args.json`` keep their on-disk format and round-trip losslessly;
  :func:`cfg_from_dict` reads the flat dict back.

Flat access is deprecated; surface the migration warnings with
:func:`set_flat_deprecation_warnings` (off by default to keep the training hot path
free of per-access overhead).
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
import os
import warnings
from dataclasses import dataclass, field

from .config_components import (
    COMPONENTS,
    FLAT_FIELD_NAMES,
    FLAT_TO_COMPONENT,
    ActionTargetCfg,
    AmpCfg,
    CheckpointCfg,
    CriticCfg,
    EnvRewardCfg,
    EprobeCfg,
    EvalCfg,
    LoggingCfg,
    LRScheduleCfg,
    NetworkCfg,
    OptimizerCfg,
    PerfSchedCfg,
    RolloutCfg,
    SelectionCfg,
    SystemsCfg,
    UpdateLoopCfg,
    flat_tuple_field_names,
)
from .env_config import EnvConfig, decode_env_config, encode_env_config

# When True, flat attribute reads/writes emit a DeprecationWarning naming the
# owning component. Off by default: the runner still reads flat extensively, and
# a warning per access would add overhead to the training hot path. Flip on
# during consumer migration to find stragglers (env: MIXMIMIC_FLAT_DEPRECATION=1).
_EMIT_FLAT_DEPRECATION = os.environ.get("MIXMIMIC_FLAT_DEPRECATION") == "1"


def set_flat_deprecation_warnings(enabled: bool) -> None:
    """Enable (or disable) DeprecationWarnings on flat ``cfg.<field>`` access."""
    global _EMIT_FLAT_DEPRECATION
    _EMIT_FLAT_DEPRECATION = bool(enabled)


def flat_field_names() -> frozenset[str]:
    """All valid flat override field names (the 96 routed fields)."""
    return FLAT_FIELD_NAMES


def valid_field_names() -> frozenset[str]:
    """All kwargs ``AlgorithmPreset()`` / ``with_overrides()`` accept.

    Union of the routed flat field names and the real (component / keeper) field
    names — used by fail-loud validation in the adapter and ``with_overrides``.
    """
    return FLAT_FIELD_NAMES | frozenset(
        f.name for f in dataclasses.fields(AlgorithmPreset)
    )


# Real (non-routed) dataclass fields on AlgorithmPreset: the component instances
# plus the two top-level keepers. Computed once after the class is defined below.
_REAL_FIELDS: frozenset[str] = frozenset()


class FlatConfigDeprecationWarning(DeprecationWarning):
    """Emitted on deprecated flat ``AlgorithmPreset`` attribute access (``cfg.<field>``).

    A distinct subclass so test runs can filter it precisely (e.g.
    ``-W always::mimic.config.FlatConfigDeprecationWarning``) without picking up
    third-party ``DeprecationWarning`` noise from torch etc.
    """


def _emit_flat_warning(name: str) -> None:
    if not _EMIT_FLAT_DEPRECATION:
        return
    comp = FLAT_TO_COMPONENT.get(name)
    where = f"cfg.{comp}.{name}" if comp else "a top-level field"
    warnings.warn(
        f"AlgorithmPreset.{name} is a deprecated flat accessor; use {where}",
        FlatConfigDeprecationWarning,
        stacklevel=3,
    )


@dataclass(init=False)
class AlgorithmPreset:
    """Layer-4 algorithm preset: composed of typed component sub-configs.

    Construction accepts either component instances (``selection=...``) or flat
    kwargs (``lr=...``, ``backend=...``) — the latter are routed into the owning
    component. Unknown keys raise ``TypeError`` (fail-loud, spec G6). Flat
    attribute access (``cfg.lr``) is a deprecated backward-compat shim routed
    through :meth:`__getattr__` / :meth:`__setattr__`.
    """

    selection: SelectionCfg = field(default_factory=SelectionCfg)
    rollout: RolloutCfg = field(default_factory=RolloutCfg)
    update_loop: UpdateLoopCfg = field(default_factory=UpdateLoopCfg)
    optimizer: OptimizerCfg = field(default_factory=OptimizerCfg)
    lr_schedule: LRScheduleCfg = field(default_factory=LRScheduleCfg)
    action_target: ActionTargetCfg = field(default_factory=ActionTargetCfg)
    critic: CriticCfg = field(default_factory=CriticCfg)
    network: NetworkCfg = field(default_factory=NetworkCfg)
    env_reward: EnvRewardCfg = field(default_factory=EnvRewardCfg)
    systems: SystemsCfg = field(default_factory=SystemsCfg)
    amp_style: AmpCfg = field(default_factory=AmpCfg)
    eprobe: EprobeCfg = field(default_factory=EprobeCfg)
    perf_sched: PerfSchedCfg = field(default_factory=PerfSchedCfg)
    logging: LoggingCfg = field(default_factory=LoggingCfg)
    checkpoint: CheckpointCfg = field(default_factory=CheckpointCfg)
    eval: EvalCfg = field(default_factory=EvalCfg)
    # ---- top-level keepers (not componentized) ----
    # DEPRECATED (Phase 7): prefer typed ``env_cfg.rewards.*``; mapped onto
    # env_cfg.rewards at runner init via apply_term_overrides. Kept top-level
    # (not routed) so it remains a plain dataclass field / serialization key.
    term_overrides: dict = field(default_factory=dict)
    # None -> runtime falls back to make_default_env_cfg() (pre-Phase-7 behavior
    # byte-for-byte). Serialized into checkpoints / args.json (spec G1).
    env_cfg: EnvConfig | None = None

    # ------------------------------------------------------------------ init
    def __init__(self, **kwargs):
        """Accept component instances, flat overrides, and the keepers.

        Unknown keys raise ``TypeError`` (mirrors the pre-split fail-loud
        contract of ``AlgorithmPreset(**kw)`` / :meth:`with_overrides`).
        """
        init: dict = {}
        flat_kwargs: dict = {}
        for k, v in kwargs.items():
            if k in _REAL_FIELDS:
                init[k] = v
            elif k in FLAT_TO_COMPONENT:
                flat_kwargs[k] = v
            else:
                raise TypeError(
                    f"AlgorithmPreset() got an unexpected keyword argument {k!r}"
                )
        # Fill defaults for unspecified real fields (fresh factories each call
        # so mutable defaults like term_overrides / component instances are not
        # shared across instances).
        for f in dataclasses.fields(AlgorithmPreset):
            if f.name in init:
                continue
            if f.default is not dataclasses.MISSING:
                init[f.name] = f.default
            elif f.default_factory is not dataclasses.MISSING:
                init[f.name] = f.default_factory()
            else:
                raise TypeError(f"AlgorithmPreset missing required field {f.name!r}")
        # Route flat overrides into their owning components.
        if flat_kwargs:
            by_comp: dict[str, dict] = {}
            for k, v in flat_kwargs.items():
                by_comp.setdefault(FLAT_TO_COMPONENT[k], {})[k] = v
            for comp_attr, sub in by_comp.items():
                init[comp_attr] = dataclasses.replace(init[comp_attr], **sub)
        for k, v in init.items():
            object.__setattr__(self, k, v)

    # ------------------------------------------------------ flat compat shim
    def __getattr__(self, name: str):
        # Only invoked when normal lookup fails — i.e. name is not a real field
        # (component / keeper). Route known flat names to the owning component.
        comp = FLAT_TO_COMPONENT.get(name)
        if comp is not None:
            _emit_flat_warning(name)
            return getattr(getattr(self, comp), name)
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def __setattr__(self, name: str, value):
        if name in _REAL_FIELDS:
            object.__setattr__(self, name, value)
            return
        comp = FLAT_TO_COMPONENT.get(name)
        if comp is not None:
            _emit_flat_warning(name)
            cur = getattr(self, comp)  # real field → normal lookup, no recursion
            object.__setattr__(
                self, comp, dataclasses.replace(cur, **{name: value})
            )
            return
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    # --------------------------------------------------------------- overrides
    def with_overrides(self, **kw) -> "AlgorithmPreset":
        """Return a copy with the given fields replaced (rejects unknown fields).

        Accepts flat kwargs (``lr=...``) routed to components, component
        instances (``optimizer=...``), and the top-level keepers (``env_cfg=...``,
        ``term_overrides=...``).

        Dual-source convergence (Phase 8, AC-9): ``hist`` is consumed at runtime
        from ``env_cfg.observations.hist`` (the runner reads ``mdp.obs_cfg.hist``);
        the flat ``hist`` field is only a legacy fallback honored when
        ``env_cfg`` is ``None`` (see the task-owned env runtime). Migrated algos
        (``supermimic`` / ``instanttrack`` / ``blinkmimic``) always carry a
        populated ``env_cfg``, so a flat ``--hist`` override would otherwise be
        silently dropped. When ``hist`` is overridden and ``env_cfg`` is present
        and not itself overridden, write the value into
        ``env_cfg.observations.hist`` so it takes effect. An explicit ``env_cfg``
        override stays authoritative (precedence: ``env_cfg`` > flat ``hist``);
        the other dual-source knobs (``num_envs`` / ``goal_frames`` /
        ``wm_window``) are read flat-side by the runner, so they need no sync.
        """
        valid = FLAT_FIELD_NAMES | _REAL_FIELDS
        unknown = set(kw) - valid
        if unknown:
            raise TypeError(f"AlgorithmPreset has no fields: {sorted(unknown)}")
        new = self
        # Group flat overrides by owning component; replace each component once.
        by_comp: dict[str, dict] = {}
        real: dict = {}
        for k, v in kw.items():
            if k in _REAL_FIELDS:
                real[k] = v
            else:
                by_comp.setdefault(FLAT_TO_COMPONENT[k], {})[k] = v
        for comp_attr, sub in by_comp.items():
            cur = getattr(new, comp_attr)
            new = dataclasses.replace(
                new, **{comp_attr: dataclasses.replace(cur, **sub)}
            )
        if real:
            new = dataclasses.replace(new, **real)
        # hist dual-source sync (see docstring).
        if new.env_cfg is not None and "hist" in kw and "env_cfg" not in kw:
            obs = dataclasses.replace(new.env_cfg.observations, hist=kw["hist"])
            new = dataclasses.replace(
                new, env_cfg=dataclasses.replace(new.env_cfg, observations=obs))
        return new


# Real field names (component attrs + keepers) — needed by __init__ / __setattr__
# before any instance exists, so compute at import time after the class is built.
_REAL_FIELDS = frozenset(f.name for f in dataclasses.fields(AlgorithmPreset))


def _jsonable(v):
    """Recursively convert tuples -> lists so the result is json-safe (round-trips)."""
    if isinstance(v, tuple):
        return [_jsonable(x) for x in v]
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    return v


def cfg_to_dict(cfg: AlgorithmPreset) -> dict:
    """Serialize an AlgorithmPreset to a **flat** json-safe dict.

    The on-disk format (checkpoint ``args`` / ``args.json``) is kept flat (97
    keys + ``env_cfg``) so old and new checkpoints remain interchangeable and the
    frozen bit-exact snapshot (``tests/fixtures/algo_registry_baseline.json``)
    keeps matching. Tuples become lists. The nested ``env_cfg`` is routed through
    its canonical serializer so it round-trips exactly (spec G1).
    """
    d: dict = {}
    for attr, _cls in COMPONENTS:
        comp = getattr(cfg, attr)
        for f in dataclasses.fields(comp):
            d[f.name] = _jsonable(getattr(comp, f.name))
    d["term_overrides"] = _jsonable(cfg.term_overrides)
    if cfg.env_cfg is not None:
        d["env_cfg"] = encode_env_config(cfg.env_cfg)
    else:
        d["env_cfg"] = None
    return d


def cfg_from_dict(d: dict) -> AlgorithmPreset:
    """Inverse of :func:`cfg_to_dict` (reads the flat dict).

    Missing fields fall back to dataclass defaults (forward-compat: an old
    checkpoint without newer fields loads safely); unknown keys are ignored
    (a checkpoint carrying extra audit metadata, e.g. ``preset_name``, is
    tolerated). List values for tuple-typed flat fields are coerced back to
    tuples. A nested component dict (forward-compat, future ``cfg_to_dict``) is
    also accepted: component-attribute keys are merged into the flat view.
    """
    flat: dict = {}
    nested: dict = {}
    for k, v in d.items():
        if k == "env_cfg":
            continue  # deserialized below
        if k in FLAT_TO_COMPONENT:
            flat[k] = v
        elif k in _REAL_FIELDS:
            nested[k] = v  # term_overrides, or a component-attr dict (forward-compat)
        # else: ignore unknown audit keys
    tfs = flat_tuple_field_names()
    for k in list(flat):
        if k in tfs and isinstance(flat[k], list):
            flat[k] = tuple(flat[k])
    cfg = AlgorithmPreset(**flat, **nested)
    raw = d.get("env_cfg", None)
    if raw is not None:
        cfg = dataclasses.replace(cfg, env_cfg=decode_env_config(raw))
    return cfg


def validate(cfg: AlgorithmPreset) -> None:
    """Front-loaded assertions: fail loudly at startup on unsupported combinations.

    Spec G6: unported systems (Phase 1b+) must raise at startup with a clear hint
    rather than silently running a non-faithful config.
    """
    # Concrete task plugins populate dynamics / gradient / runner registries;
    # the generic framework resolves the plugin without importing a task itself.
    from mimic.plugins import get_task
    get_task(cfg.selection.task, cfg.selection.robot).register_components()
    from mimicore import registry as _reg
    if cfg.selection.dynamics == "exact_sim":
        raise NotImplementedError(
            "dynamics='exact_sim' requires nablaengine (not installed in this "
            "environment); unblock: install nablaengine + a patched mujoco_warp "
            "with analytic adjoints, then register ExactDifferentiableSim. "
            "Deferred per spec §3.2 / Q1 — no silent fallback to learned_wm."
        )
    if cfg.selection.dynamics not in _reg.DYNAMICS:
        raise ValueError(f"unknown dynamics {cfg.selection.dynamics!r}; registered: {sorted(_reg.DYNAMICS)}")
    if cfg.selection.gradient not in _reg.GRADIENTS:
        raise ValueError(f"unknown gradient {cfg.selection.gradient!r}; registered: {sorted(_reg.GRADIENTS)}")
    if cfg.action_target.at_steps < 0:
        raise ValueError(f"at_steps must be >= 0, got {cfg.action_target.at_steps}")
    if cfg.selection.backend == "jax_multigpu":
        # Real multi-GPU jax pipeline (JaxPipelineRunner) is deferred: it needs
        # >=4 GPUs + mujoco.mjx (the real jax sim). Fail loud with an unblock
        # hint rather than silently falling back to jax_1gpu / eager (spec G6).
        raise NotImplementedError(
            "backend='jax_multigpu' requires >=4 GPUs and mujoco.mjx (the real "
            "multi-GPU jax pipeline runner); unblock: install mujoco with MJX "
            "support and run on a >=4-GPU node. Deferred per spec Phase 4 — no "
            "silent fallback to jax_1gpu/eager."
        )
    if cfg.selection.backend not in ("eager", "cuda_graph", "jax_1gpu"):
        raise ValueError(f"unknown backend {cfg.selection.backend!r}")
    if cfg.selection.backend == "cuda_graph":
        # cuda_graph capture hard deps must be enabled (spec G6: no silent degradation).
        if not (cfg.perf_sched.fused_adam and cfg.perf_sched.no_sync):
            raise NotImplementedError(
                "backend='cuda_graph' requires fused_adam=True and no_sync=True "
                "(capture hard deps; land in Phase 1b-2)"
            )
    if cfg.selection.backend == "jax_1gpu":
        # jax backend lands in Phase 1b-3; fail loud with a phase hint if jax is absent
        # (spec G6 / NFR-2) rather than silently running a non-faithful config. Check
        # importability without importing jax at module top (config is imported widely).
        if importlib.util.find_spec("jax") is None:
            raise NotImplementedError(
                "backend='jax_1gpu' requires jax to be installed (Phase 1b-3). "
                "Install with: pip install 'jax[cuda12]' (GPU) or `pip install jax` (CPU)."
            )
    if cfg.selection.dynamics == "learned_wm" and cfg.optimizer.wm_opt not in ("adam", "muon"):
        raise ValueError(f"unknown wm_opt {cfg.optimizer.wm_opt!r}")
    if cfg.optimizer.pi_opt not in ("adam", "muon"):
        raise ValueError(f"unknown pi_opt {cfg.optimizer.pi_opt!r}")
    # muon (wm_opt/pi_opt) and wm_mirror landed in Phase 1b-1 — accepted here.
    # pi_ema > 0 accepted (Phase 6): policy EMA is implemented in the runner + checkpoint.
    if cfg.perf_sched.amp not in ("none", "bf16"):
        raise ValueError(f"unknown amp {cfg.perf_sched.amp!r}")
    # ---- AMP style reward (default-off): front-load dependency / range checks ----
    if cfg.amp_style.amp_enabled:
        if not cfg.amp_style.amp_expert_dir:
            raise ValueError("amp_enabled requires amp_expert_dir (a directory of expert .npz clips)")
        if not (0.0 <= cfg.amp_style.amp_task_lerp <= 1.0):
            raise ValueError(f"amp_task_lerp must be in [0, 1], got {cfg.amp_style.amp_task_lerp}")
        if cfg.amp_style.amp_lr <= 0 or cfg.amp_style.amp_batch < 1 or not cfg.amp_style.amp_disc_hidden:
            raise ValueError(
                "AMP needs amp_lr > 0, amp_batch >= 1 and a non-empty amp_disc_hidden; "
                f"got lr={cfg.amp_style.amp_lr}, batch={cfg.amp_style.amp_batch}, "
                f"hidden={cfg.amp_style.amp_disc_hidden}"
            )
        if not cfg.amp_style.amp_anchor_name:
            raise ValueError("amp_anchor_name must be non-empty")
    # ---- Phase 6 (T4): lr schedule deadline requires a return trigger ----
    # Mirrors instantTrack train.py L211: ``assert not args.lr_decay_by or args.lr_decay_ret > 0``.
    if cfg.lr_schedule.lr_decay_by and not cfg.lr_schedule.lr_decay_ret > 0:
        raise ValueError("lr_decay_by requires lr_decay_ret > 0 (mirrors --lr_decay_by needs --lr_decay_ret)")
    # ---- Phase 6 (T5): reset_masked needs bin_fix (front-load the env assert, G6) ----
    if cfg.env_reward.reset_masked and not cfg.env_reward.bin_fix:
        raise ValueError("reset_masked requires bin_fix=True (the index_put_ update keeps an arbitrary episode per bin)")
    # ---- Phase 6 (T6): eprobe dependency rules (mirror instantTrack train.py L210 / L819 / L820) ----
    if cfg.eprobe.eprobe_share > 0 and not cfg.systems.pi_ema > 0:
        raise ValueError("eprobe_share > 0 requires pi_ema > 0 (the sweep rolls out the EMA policy)")
    if cfg.eprobe.eprobe_async and not cfg.eprobe.eprobe_share > 0:
        raise ValueError("eprobe_async requires eprobe_share > 0")
    if cfg.eprobe.eprobe_async and not cfg.eprobe.eprobe_graph:
        raise ValueError("eprobe_async requires eprobe_graph")
    # ---- Phase 6 (T7): performance-scheduling dependency rules (mirror instantTrack train.py L353/L363/L708/L795) ----
    if cfg.perf_sched.collect_graph and not cfg.perf_sched.graph_early:
        raise ValueError("collect_graph requires graph_early (capture needs a static device-side buffer size)")
    if cfg.perf_sched.overlap_collect and not (cfg.perf_sched.collect_graph and cfg.env_reward.reset_masked and cfg.perf_sched.no_sync):
        raise ValueError("overlap_collect requires collect_graph + reset_masked + no_sync (mirrors --overlap_collect)")
    if cfg.perf_sched.overlap_critic and not cfg.perf_sched.overlap_wm:
        raise ValueError("overlap_critic requires overlap_wm (mirrors --overlap_critic needs --overlap_wm)")
    if cfg.eprobe.eprobe_graph and not cfg.perf_sched.collect_graph:
        raise ValueError("eprobe_graph requires collect_graph (the sweep capture shares the collect-graph infrastructure)")
    # ---- Phase 10 (T1): NablaMimic deferred config validation (fail-loud, spec G6) ----
    if cfg.env_reward.reset_sampling not in ("supermimic", "uniform"):
        raise ValueError(
            f"reset_sampling must be 'supermimic' or 'uniform', got {cfg.env_reward.reset_sampling!r}")
    if cfg.env_reward.uniform_over not in ("bins", "frames"):
        raise ValueError(
            f"uniform_over must be 'bins' or 'frames', got {cfg.env_reward.uniform_over!r}")
    if cfg.env_reward.term_penalty is not None:
        tp = cfg.env_reward.term_penalty
        if (not isinstance(tp, (tuple, list)) or len(tp) != 3
                or not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in tp)):
            raise ValueError(
                "term_penalty must be None or a 3-tuple of finite floats "
                f"(W, DZ0, DTILT0), got {tp!r}")
    # ---- Phase 10 Batch 2: action-target recipe + policy arch validation (fail-loud) ----
    if cfg.action_target.at_kwin < 1:
        raise ValueError(f"at_kwin must be >= 1, got {cfg.action_target.at_kwin}")
    if cfg.action_target.at_lr < 0:
        raise ValueError(f"at_lr must be >= 0, got {cfg.action_target.at_lr}")
    if not (0.0 <= cfg.action_target.at_delta_floor <= 1.0):
        raise ValueError(f"at_delta_floor must be in [0.0, 1.0], got {cfg.action_target.at_delta_floor}")
    if cfg.env_reward.enc_hoist and not cfg.env_reward.anchor_to_decoder:
        raise ValueError(
            "enc_hoist requires anchor_to_decoder=True (the hoisted encoder only "
            "sees the reference goal; the anchor tail is routed straight to the decoder)")
    # ---- checkpoint io mutex (Phase 2) ----
    if cfg.checkpoint.resume and cfg.eval.play:
        raise ValueError("resume (continue training) and play (eval) are mutually exclusive")
    if cfg.checkpoint.ckpt is not None and not cfg.eval.play:
        raise ValueError("--ckpt is only meaningful in play (eval) mode; pass --play")
    # ---- Phase 7 (T7): env-cfg consistency rules (fail-loud, spec G6 / NFR-5) ----
    # Only validate an explicitly-provided env_cfg; ``None`` -> the runtime falls
    # back to make_default_env_cfg(), whose defaults are valid by construction.
    # Component cfg unknown fields already fail loud at construction (dataclass
    # TypeError, T1 TR-1.2); here we reject semantically illegal values.
    if cfg.env_cfg is not None:
        t = cfg.env_cfg.terminations
        if t.term_height <= 0 or t.term_tilt <= 0:
            raise ValueError(
                f"env_cfg.terminations: term_height ({t.term_height}) and "
                f"term_tilt ({t.term_tilt}) must be > 0")
        if cfg.env_cfg.observations.hist < 1:
            raise ValueError(
                f"env_cfg.observations.hist must be >= 1, got {cfg.env_cfg.observations.hist}")
        if cfg.env_cfg.scene.num_envs <= 0:
            raise ValueError(
                f"env_cfg.scene.num_envs must be > 0, got {cfg.env_cfg.scene.num_envs}")
        if cfg.env_cfg.commands.goal_frames < 1:
            raise ValueError(
                f"env_cfg.commands.goal_frames must be >= 1, got {cfg.env_cfg.commands.goal_frames}")
    # ---- Phase 8: wm_window moved to the per-algorithm WMCfg; the flat field is
    # projected from it by the adapter and is always present (even when env_cfg is
    # None), so validate it at top level rather than under the env_cfg block. ----
    if cfg.rollout.wm_window < 1:
        raise ValueError(f"wm_window must be >= 1, got {cfg.rollout.wm_window}")

"""Layer-4 config: :class:`AlgorithmPreset` + validation.

A preset selects the L2 axes (dynamics / gradient) and the L3 backend, carries all
numeric hyperparameters, and may override individual term weights via
``term_overrides``. Defaults reproduce the SuperMimic paper baseline (= instantTrack
with no flags), copied verbatim from ``instantTrack/train.py`` argparse — never
fabricated. Spec G6: every critical field has an explicit default; missing values
raise rather than silently falling back.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import math
from dataclasses import dataclass, field


@dataclass
class AlgorithmPreset:
    # ---- L2 / L3 selection ----
    task: str = "tracking"
    robot: str = "g1"
    dynamics: str = "learned_wm"      # "learned_wm" | "toy" (declared Phase 2; registry-consumed Phase 3; exact_sim deferred)
    gradient: str = "direct_bptt"    # "direct_bptt" | "perrow_clip_target" (declared Phase 2; registry-consumed Phase 3)
    backend: str = "eager"           # "eager" | "cuda_graph" | "jax_1gpu" (jax landed Phase 1b-3)
    layout: str = "1GPU"
    # ---- term-level overrides (explicit; unknown keys raise in assemble) ----
    # DEPRECATED (Phase 7): prefer the typed ``env_cfg.rewards.*`` fields as the
    # single source of truth. This dict is kept as a backward-compatible alias: at
    # runner init it is mapped onto ``env_cfg.rewards`` via ``apply_term_overrides``,
    # with behavior identical to pre-Phase-7 (unknown keys still raise KeyError).
    term_overrides: dict = field(default_factory=dict)
    # ---- env component config (Phase 7): declarative, composable, serializable ----
    # None -> the runtime falls back to make_default_env_cfg() (== the pre-Phase-7
    # hardcoded behavior byte-for-byte). Serialized into checkpoints / args.json so a
    # run's full env config is self-contained (spec G1). Old checkpoints without this
    # key load as None (forward-compat in cfg_from_dict).
    env_cfg: "TrackingEnvCfg | None" = None
    # ---- loop / rollout ----
    num_envs: int = 4096
    iterations: int = 320_000
    buffer_steps: int = 1000
    utd: float = 0.4                  # updates per vectorized simulator step
    horizon: int = 32                 # H, imagined BPTT length
    goal_frames: int = 10             # K
    hist: int = 10                    # Hh, observation history
    wm_window: int = 8                # k, WM autoregressive window
    wm_batches: int = 10
    wm_batch: int = 2048
    pi_batch: int = 4096
    warmup_steps: int = 64
    wm_only_iters: int = 500          # policy starts after this many WM-only iters
    # ---- optimizer / objective ----
    lr: float = 2e-4
    gamma: float = 0.99
    lam: float = 0.95                 # GAE lambda
    action_noise: float = 0.1
    critic_epochs: int = 5
    critic_minibatches: int = 4
    pi_beta1: float = 0.9
    pi_clip_value: float = 0.1        # element-wise grad clip after the norm clip (<=0: off)
    act_cot_clip: float | None = None  # per-row action-cotangent clip kappa (None: off) — Phase 3 NablaMimic
    at_steps: int = 0                  # action-target regression steps/update (0: degenerate to direct) — Phase 3
    at_delta: float = 0.0              # action-target RMS step size delta — Phase 3
    at_kwin: int = 1                   # Phase 10 B2: PODS ring-buffer window count K (source action_target[1])
    at_lr: float = 0.0                 # Phase 10 B2: dedicated action-target regression Adam lr (0.0 = reuse opt_pi)
    at_delta_floor: float = 1.0        # Phase 10 B2: cosine-anneal floor for at_delta (1.0 = no anneal)
    pi_lr_mult: float = 1.0
    lr_decay_iters: int = 250_000     # cosine LR horizon
    lr_decay_ret: float = 0.0         # Phase 6: trigger pi-LR ramp when training return reaches this (0 = off)
    lr_decay_len: int = 300           # Phase 6: iters to ramp pi_mult pi_lr_mult -> 1 after the trigger
    lr_decay_by: int = 0              # Phase 6: deadline iter to force the trigger at latest (0 = no deadline)
    pi_anneal_len: int = 0            # Phase 6: cosine-anneal pi_mult 1 -> pi_anneal_min after the ramp (0 = off)
    pi_anneal_min: float = 0.1        # Phase 6: floor of the pi_anneal cosine
    # ---- network widths ----
    wm_hidden: tuple[int, ...] = (2048, 2048, 2048)
    enc_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    dec_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    wm_structured: bool = False
    # ---- env / reward toggles ----
    contact_reward: float = 0.0
    fail_reset: float = 0.0
    bin_fix: bool = False
    reset_masked: bool = False        # Phase 6: capturable masked reset + bin_w_avg gate (mirrors --reset_masked); needs bin_fix
    pi_ref_skip: bool = False
    ref_contact_fix: bool = False
    # ---- NablaMimic deferred systems (Phase 10): modeled from NablaMimic/src/nablamimic/train.py.
    # Defaults reproduce MIXMIMIC's current behavior so the 3 migrated algos stay bit-exact;
    # nablamimic / shac override these in their per-algorithm configs. ----
    critic_pre_state: bool = True          # fit critic on the pre-transition (start) state; False = post-transition
    term_penalty: tuple[float, float, float] | None = None  # (W, DZ0, DTILT0) smooth termination penalty; None = off
    reset_sampling: str = "supermimic"     # "supermimic" (return-weighted 1 s bins) | "uniform"
    uniform_over: str = "bins"             # uniform reset part over "bins" (1 s) | "frames"
    anchor_to_decoder: bool = False        # Phase 10 B2: route goal anchor-orientation tail to decoder (source --anchor-to-decoder)
    enc_hoist: bool = False                # Phase 10 B2: hoist goal encoder off the rollout (source --enc_hoist); needs anchor_to_decoder
    # ---- play / eval ----
    play: bool = False                # eval_mode: no DR / obs-noise / push, no auto-reset
    # ---- systems ----
    wm_opt: str = "adam"              # "adam" | "muon" (muon landed in Phase 1b-1)
    pi_opt: str = "adam"
    wm_mirror: float = 0.0            # mirror-augmentation share (Phase 1b-1; >0 enables it)
    pi_ema: float = 0.0               # policy EMA decay (Phase 6; 0 = off, >0 enables Polyak EMA of the policy)
    actor_ema_warmup: bool = False    # Phase 10: warm EMA decay to min(pi_ema, (1+n)/(10+n)) (NablaMimic --actor-ema-warmup)
    fused_rot: bool = False           # elementwise 3x3 products (fused by torch.compile); Phase 6 — mirrors --fused_rot
    batch_goal_enc: bool = False      # encode all H x B policy goals at once (off the serial chain); Phase 6 — mirrors --batch_goal_enc
    # ---- eprobe (Phase 6 T6): evaluation-guided reset steering (mirrors instantTrack --eprobe_*) ----
    eprobe_active: int = 0            # probe N tiles per sweep (0 = all tiles); needs eprobe_share > 0
    eprobe_share: float = 0.0         # share of resets sent to pre-failure windows (0 = off → whole subsystem inert)
    eprobe_tile: int = 300            # frames per probe tile
    eprobe_lead_min: int = 200        # min random lead before the tile start
    eprobe_lead_max: int = 450        # max random lead before the tile start
    eprobe_every: int = 250           # sweep cadence in iterations
    eprobe_start: int = 1250          # first sweep iteration
    eprobe_win: int = 10              # bins (~1 s) before a failure that receive focus resets
    eprobe_decay: float = 0.5         # per-sweep decay of the failure counts
    eprobe_graph: bool = False        # capture the sweep step (perf only; numerically == eager) — needs collect_graph (T7)
    eprobe_async: int = 0             # run the sweep on a side CUDA stream (needs eprobe_graph)
    # ---- performance scheduling (Phase 6 T7): all default-off → bit-exact identical to pre-T7 ----
    collect_graph: bool = False       # capture one collection step into a CUDA graph (needs graph_early); mirrors --collect_graph
    graph_early: bool = False         # capture from iter 0 (device-side size) instead of waiting for a full buffer; mirrors --graph_early
    overlap_collect: bool = False     # run collection on a side stream (needs collect_graph + reset_masked + no_sync); mirrors --overlap_collect
    overlap_wm: bool = False          # run wm_update on a side stream concurrent with the next policy update (cuda_graph only); mirrors --overlap_wm
    overlap_critic: bool = False      # train critic on a side stream concurrent with the next policy update (needs overlap_wm); mirrors --overlap_critic
    static_compile: bool = False      # torch.compile every compiled subgraph on static shapes; mirrors --static_compile
    compile_more: bool = False        # also compile reward/termination/obs/goal (FK + rotations); mirrors --compile_more
    fused_adam: bool = False          # fused Adam kernel (cuda_graph capture hard dep; Phase 1b-2)
    no_sync: bool = False             # no host sync in the update path (cuda_graph capture hard dep; Phase 1b-2)
    amp: str = "none"                 # "none" | "bf16"
    log_every: int = 50
    seed: int = 0
    max_hours: float | None = None
    motion_dir: str | None = None     # None -> robot spec default
    log_dir: str | None = None
    # ---- checkpoint / io (Phase 2): save / resume / eval ----
    run_dir: str | None = None        # checkpoint + args.json + train_log.csv dir; None = no disk IO
    ckpt: str | None = None           # --play --ckpt: policy weights to evaluate
    resume: str | None = None         # --resume: last.pt to continue training from
    ckpt_every: int | None = None     # save every N iters (None = off); also always saves at the end
    ckpt_minutes: float = 3.0         # save every M wall-clock minutes (0 = off)
    ckpt_light: bool = False          # also write eval-only ckpt_%06d.pt alongside last.pt

    def with_overrides(self, **kw) -> "AlgorithmPreset":
        """Return a copy with the given fields replaced (rejects unknown fields).

        Dual-source convergence (Phase 8, AC-9): ``hist`` is consumed at runtime
        from ``env_cfg.observations.hist`` (the runner reads ``mdp.obs_cfg.hist``);
        the flat ``hist`` field is only a legacy fallback honored when
        ``env_cfg`` is ``None`` (see ``build_g1_runtime``). Migrated algos
        (``supermimic`` / ``instanttrack`` / ``blinkmimic``) always carry a
        populated ``env_cfg``, so a flat ``--hist`` override would otherwise be
        silently dropped — a behavior change vs. pre-migration (where ``env_cfg``
        was ``None`` and the flat value took effect). When ``hist`` is overridden
        and ``env_cfg`` is present and not itself overridden, write the value into
        ``env_cfg.observations.hist`` so it takes effect. An explicit ``env_cfg``
        override stays authoritative (precedence: ``env_cfg`` > flat ``hist``);
        the other dual-source knobs (``num_envs`` / ``goal_frames`` /
        ``wm_window``) are read flat-side by the runner, so they need no sync.
        """
        unknown = set(kw) - {f.name for f in dataclasses.fields(self)}
        if unknown:
            raise TypeError(f"AlgorithmPreset has no fields: {sorted(unknown)}")
        new = dataclasses.replace(self, **kw)
        if new.env_cfg is not None and "hist" in kw and "env_cfg" not in kw:
            obs = dataclasses.replace(new.env_cfg.observations, hist=kw["hist"])
            new = dataclasses.replace(
                new, env_cfg=dataclasses.replace(new.env_cfg, observations=obs))
        return new


_TUPLE_FIELDS = {f.name for f in dataclasses.fields(AlgorithmPreset)
                 if "tuple" in str(f.type)}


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
    """Serialize an AlgorithmPreset to a json-safe dict (tuples become lists).

    Used as the ``args`` field written into checkpoints and ``args.json`` so a
    checkpoint is self-contained and rebuildable without the CLI (spec G1). The
    nested ``env_cfg`` is routed through its canonical serializer
    (:func:`tasks.tracking.config.g1.env_cfg.env_cfg_to_dict`) so the component cfg
    round-trips exactly and stays a single source of truth.
    """
    d = {k: _jsonable(v) for k, v in dataclasses.asdict(cfg).items()}
    if cfg.env_cfg is not None:
        from tasks.tracking.config.g1.env_cfg import env_cfg_to_dict
        d["env_cfg"] = env_cfg_to_dict(cfg.env_cfg)
    return d


def cfg_from_dict(d: dict) -> AlgorithmPreset:
    """Inverse of :func:`cfg_to_dict`.

    Missing fields fall back to dataclass defaults (forward-compat: an old
    checkpoint without newer fields loads safely); unknown keys are ignored
    (a checkpoint carrying extra audit metadata, e.g. ``preset_name``, is
    tolerated). List values for tuple-typed fields are coerced back to tuples.
    """
    kwargs = {}
    for f in dataclasses.fields(AlgorithmPreset):
        if f.name in d:
            val = d[f.name]
            if f.name in _TUPLE_FIELDS and isinstance(val, list):
                val = tuple(val)
            kwargs[f.name] = val
    # env_cfg: deserialize the nested component cfg (forward-compat: a missing key
    # or an explicit None leaves env_cfg at its field default None; the runtime then
    # falls back to make_default_env_cfg()). Unknown nested keys are tolerated by
    # env_cfg_from_dict, matching the top-level ignore-unknown strategy.
    if "env_cfg" in kwargs:
        from tasks.tracking.config.g1.env_cfg import env_cfg_from_dict as _env_from
        raw = kwargs.pop("env_cfg")
        kwargs["env_cfg"] = None if raw is None else _env_from(raw)
    return AlgorithmPreset(**kwargs)


def validate(cfg: AlgorithmPreset) -> None:
    """Front-loaded assertions: fail loudly at startup on unsupported combinations.

    Spec G6: unported systems (Phase 1b+) must raise at startup with a clear hint
    rather than silently running a non-faithful config.
    """
    # dynamics: consult the populated registry. Importing the package triggers
    # @register_dynamics; validate() is called both by assemble.py and directly
    # by tests, so populate here rather than relying on an external import (G6 / F5.2).
    import tasks.tracking.dynamics  # noqa: F401
    import tasks.tracking.gradients  # noqa: F401
    from mimicore import registry as _reg
    if cfg.dynamics == "exact_sim":
        raise NotImplementedError(
            "dynamics='exact_sim' requires nablaengine (not installed in this "
            "environment); unblock: install nablaengine + a patched mujoco_warp "
            "with analytic adjoints, then register ExactDifferentiableSim. "
            "Deferred per spec §3.2 / Q1 — no silent fallback to learned_wm."
        )
    if cfg.dynamics not in _reg.DYNAMICS:
        raise ValueError(f"unknown dynamics {cfg.dynamics!r}; registered: {sorted(_reg.DYNAMICS)}")
    if cfg.gradient not in _reg.GRADIENTS:
        raise ValueError(f"unknown gradient {cfg.gradient!r}; registered: {sorted(_reg.GRADIENTS)}")
    if cfg.at_steps < 0:
        raise ValueError(f"at_steps must be >= 0, got {cfg.at_steps}")
    if cfg.backend == "jax_multigpu":
        # Real multi-GPU jax pipeline (JaxPipelineRunner) is deferred: it needs
        # >=4 GPUs + mujoco.mjx (the real jax sim). Fail loud with an unblock
        # hint rather than silently falling back to jax_1gpu / eager (spec G6).
        raise NotImplementedError(
            "backend='jax_multigpu' requires >=4 GPUs and mujoco.mjx (the real "
            "multi-GPU jax pipeline runner); unblock: install mujoco with MJX "
            "support and run on a >=4-GPU node. Deferred per spec Phase 4 — no "
            "silent fallback to jax_1gpu/eager."
        )
    if cfg.backend not in ("eager", "cuda_graph", "jax_1gpu"):
        raise ValueError(f"unknown backend {cfg.backend!r}")
    if cfg.backend == "cuda_graph":
        # cuda_graph capture hard deps must be enabled (spec G6: no silent degradation).
        if not (cfg.fused_adam and cfg.no_sync):
            raise NotImplementedError(
                "backend='cuda_graph' requires fused_adam=True and no_sync=True "
                "(capture hard deps; land in Phase 1b-2)"
            )
    if cfg.backend == "jax_1gpu":
        # jax backend lands in Phase 1b-3; fail loud with a phase hint if jax is absent
        # (spec G6 / NFR-2) rather than silently running a non-faithful config. Check
        # importability without importing jax at module top (config is imported widely).
        if importlib.util.find_spec("jax") is None:
            raise NotImplementedError(
                "backend='jax_1gpu' requires jax to be installed (Phase 1b-3). "
                "Install with: pip install 'jax[cuda12]' (GPU) or `pip install jax` (CPU)."
            )
    if cfg.dynamics == "learned_wm" and cfg.wm_opt not in ("adam", "muon"):
        raise ValueError(f"unknown wm_opt {cfg.wm_opt!r}")
    if cfg.pi_opt not in ("adam", "muon"):
        raise ValueError(f"unknown pi_opt {cfg.pi_opt!r}")
    # muon (wm_opt/pi_opt) and wm_mirror landed in Phase 1b-1 — accepted here.
    # pi_ema > 0 accepted (Phase 6): policy EMA is implemented in the runner + checkpoint.
    if cfg.amp not in ("none", "bf16"):
        raise ValueError(f"unknown amp {cfg.amp!r}")
    # ---- Phase 6 (T4): lr schedule deadline requires a return trigger ----
    # Mirrors instantTrack train.py L211: ``assert not args.lr_decay_by or args.lr_decay_ret > 0``.
    if cfg.lr_decay_by and not cfg.lr_decay_ret > 0:
        raise ValueError("lr_decay_by requires lr_decay_ret > 0 (mirrors --lr_decay_by needs --lr_decay_ret)")
    # ---- Phase 6 (T5): reset_masked needs bin_fix (front-load the env assert, G6) ----
    if cfg.reset_masked and not cfg.bin_fix:
        raise ValueError("reset_masked requires bin_fix=True (the index_put_ update keeps an arbitrary episode per bin)")
    # ---- Phase 6 (T6): eprobe dependency rules (mirror instantTrack train.py L210 / L819 / L820) ----
    if cfg.eprobe_share > 0 and not cfg.pi_ema > 0:
        raise ValueError("eprobe_share > 0 requires pi_ema > 0 (the sweep rolls out the EMA policy)")
    if cfg.eprobe_async and not cfg.eprobe_share > 0:
        raise ValueError("eprobe_async requires eprobe_share > 0")
    if cfg.eprobe_async and not cfg.eprobe_graph:
        raise ValueError("eprobe_async requires eprobe_graph")
    # ---- Phase 6 (T7): performance-scheduling dependency rules (mirror instantTrack train.py L353/L363/L708/L795) ----
    if cfg.collect_graph and not cfg.graph_early:
        raise ValueError("collect_graph requires graph_early (capture needs a static device-side buffer size)")
    if cfg.overlap_collect and not (cfg.collect_graph and cfg.reset_masked and cfg.no_sync):
        raise ValueError("overlap_collect requires collect_graph + reset_masked + no_sync (mirrors --overlap_collect)")
    if cfg.overlap_critic and not cfg.overlap_wm:
        raise ValueError("overlap_critic requires overlap_wm (mirrors --overlap_critic needs --overlap_wm)")
    if cfg.eprobe_graph and not cfg.collect_graph:
        raise ValueError("eprobe_graph requires collect_graph (the sweep capture shares the collect-graph infrastructure)")
    # ---- Phase 10 (T1): NablaMimic deferred config validation (fail-loud, spec G6) ----
    if cfg.reset_sampling not in ("supermimic", "uniform"):
        raise ValueError(
            f"reset_sampling must be 'supermimic' or 'uniform', got {cfg.reset_sampling!r}")
    if cfg.uniform_over not in ("bins", "frames"):
        raise ValueError(
            f"uniform_over must be 'bins' or 'frames', got {cfg.uniform_over!r}")
    if cfg.term_penalty is not None:
        tp = cfg.term_penalty
        if (not isinstance(tp, (tuple, list)) or len(tp) != 3
                or not all(isinstance(x, (int, float)) and math.isfinite(float(x)) for x in tp)):
            raise ValueError(
                "term_penalty must be None or a 3-tuple of finite floats "
                f"(W, DZ0, DTILT0), got {tp!r}")
    # ---- Phase 10 Batch 2: action-target recipe + policy arch validation (fail-loud) ----
    if cfg.at_kwin < 1:
        raise ValueError(f"at_kwin must be >= 1, got {cfg.at_kwin}")
    if cfg.at_lr < 0:
        raise ValueError(f"at_lr must be >= 0, got {cfg.at_lr}")
    if not (0.0 <= cfg.at_delta_floor <= 1.0):
        raise ValueError(f"at_delta_floor must be in [0.0, 1.0], got {cfg.at_delta_floor}")
    if cfg.enc_hoist and not cfg.anchor_to_decoder:
        raise ValueError(
            "enc_hoist requires anchor_to_decoder=True (the hoisted encoder only "
            "sees the reference goal; the anchor tail is routed straight to the decoder)")
    # ---- checkpoint io mutex (Phase 2) ----
    if cfg.resume and cfg.play:
        raise ValueError("resume (continue training) and play (eval) are mutually exclusive")
    if cfg.ckpt is not None and not cfg.play:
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
    if cfg.wm_window < 1:
        raise ValueError(f"wm_window must be >= 1, got {cfg.wm_window}")

"""Shared base config classes for the 5-way per-algorithm config split (Phase 8).

These 3 dataclasses (``BaseWMCfg`` / ``BaseEnvRLCfg`` / ``BaseWMRLCfg``) hold the
algorithm hyperparameters that today live flat on :class:`AlgorithmPreset`, split
by concern:

* ``WMCfg``   — world-model architecture + imagined-rollout shape
* ``EnvRLCfg`` — sim-side RL execution + policy-training knobs
* ``WMRLCfg``  — world-model-side training loop + shared base lr

Every field default is copied **verbatim** from ``AlgorithmPreset`` (config.py),
so a default base instance projects to a byte-identical ``AlgorithmPreset``
(defaults reproduce the SuperMimic paper baseline). Each per-algorithm subdir
subclasses these and overrides only its diff vs. SuperMimic — see the
``field-ownership table`` in ``.trae/specs/phase8-algo-config-registry/spec.md``.

These are the **single authoritative source** (Q2): ``AlgorithmPreset`` degrades
to a compatibility projection produced by :mod:`adapter`, and no longer maintains
independent defaults for these fields. Unknown fields raise ``TypeError`` at
construction (fail-loud, spec G6).
"""
from __future__ import annotations

from dataclasses import dataclass

# NOTE: every subclass of these base configs MUST also be decorated with
# ``@dataclass``. An undecorated subclass inherits the base ``__init__`` (which
# carries the base defaults) and the base ``_FIELDS``, so a field override
# declared in the subclass body is silently shadowed: ``Sub().x`` returns the
# base default even though the class attribute ``Sub.x`` holds the override.
@dataclass
class BaseWMCfg:
    """World-model architecture + imagined-rollout shape.

    ``wm_window`` moved here from ``env_cfg.commands`` in Phase 8: it is consumed
    exclusively on the WM rollout path (runner ``wm_update``), so the world-model
    config owns it; the flat ``AlgorithmPreset.wm_window`` is a projection.
    """

    wm_hidden: tuple[int, ...] = (2048, 2048, 2048)
    enc_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    dec_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    wm_structured: bool = False
    horizon: int = 32
    wm_window: int = 8
    wm_mirror: float = 0.0


@dataclass
class BaseEnvRLCfg:
    """Sim-side RL execution + policy-training knobs.

    Owns the execution backend / layout, policy optimizer + GAE, rollout-buffer
    sizing, env/reward toggles, perf-scheduling flags, and the pi-LR ramp
    schedule. The shared base ``lr`` is owned by :class:`BaseWMRLCfg`; here
    ``pi_lr_mult`` scales it for the policy optimizer.
    """

    backend: str = "eager"
    layout: str = "1GPU"
    pi_opt: str = "adam"
    pi_batch: int = 4096
    pi_lr_mult: float = 1.0
    pi_beta1: float = 0.9
    pi_clip_value: float = 0.1
    pi_ema: float = 0.0
    gamma: float = 0.99
    lam: float = 0.95
    action_noise: float = 0.1
    critic_epochs: int = 5
    critic_minibatches: int = 4
    buffer_steps: int = 1000
    warmup_steps: int = 64
    contact_reward: float = 0.0
    fail_reset: float = 0.0
    bin_fix: bool = False
    reset_masked: bool = False
    pi_ref_skip: bool = False
    ref_contact_fix: bool = False
    fused_adam: bool = False
    no_sync: bool = False
    fused_rot: bool = False
    batch_goal_enc: bool = False
    collect_graph: bool = False
    graph_early: bool = False
    overlap_collect: bool = False
    overlap_wm: bool = False
    overlap_critic: bool = False
    static_compile: bool = False
    compile_more: bool = False
    amp: str = "none"
    lr_decay_ret: float = 0.0
    lr_decay_len: int = 300
    lr_decay_by: int = 0
    pi_anneal_len: int = 0
    pi_anneal_min: float = 0.1
    # ---- NablaMimic deferred systems (Phase 10): defaults reproduce current behavior;
    # nablamimic / shac override these in their per-algorithm configs. ----
    critic_pre_state: bool = True
    term_penalty: tuple[float, float, float] | None = None
    reset_sampling: str = "supermimic"
    uniform_over: str = "bins"
    actor_ema_warmup: bool = False
    # ---- Phase 10 Batch 2: policy-architecture knobs (default-off → bit-exact) ----
    anchor_to_decoder: bool = False
    enc_hoist: bool = False


@dataclass
class BaseWMRLCfg:
    """World-model-side training loop + shared base lr.

    ``lr`` is the shared base learning rate used by the WM / policy / critic
    optimizers (the policy effective lr is ``lr * pi_lr_mult``, with the multiplier
    in :class:`BaseEnvRLCfg`). Owning ``lr`` here makes it a single source —
    there is no second ``wm_lr`` field to drift.
    """

    lr: float = 2e-4
    lr_decay_iters: int = 250_000
    wm_opt: str = "adam"
    wm_batch: int = 2048
    wm_batches: int = 10
    utd: float = 0.4
    iterations: int = 320_000
    wm_only_iters: int = 500
    # eprobe (evaluation-guided reset steering) — all default-off → inert
    eprobe_active: int = 0
    eprobe_share: float = 0.0
    eprobe_tile: int = 300
    eprobe_lead_min: int = 200
    eprobe_lead_max: int = 450
    eprobe_every: int = 250
    eprobe_start: int = 1250
    eprobe_win: int = 10
    eprobe_decay: float = 0.5
    eprobe_graph: bool = False
    eprobe_async: int = 0
    # checkpoint cadence during training (algorithm defaults; per-run *paths*
    # -- ckpt/resume/run_dir -- stay CLI-only on AlgorithmPreset)
    ckpt_every: int | None = None
    ckpt_minutes: float = 3.0
    ckpt_light: bool = False
    # NablaMimic action-target recipe (unused by the 3 in-scope algos; kept default)
    act_cot_clip: float | None = None
    at_steps: int = 0
    at_delta: float = 0.0
    at_kwin: int = 1                 # Phase 10 B2: PODS ring-buffer window count K (source action_target[1])
    at_lr: float = 0.0               # Phase 10 B2: dedicated regression Adam lr (0.0 = reuse opt_pi, back-compat)
    at_delta_floor: float = 1.0      # Phase 10 B2: cosine-anneal floor for at_delta (1.0 = no anneal)

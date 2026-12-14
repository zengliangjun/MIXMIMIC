"""Component config dataclasses for :class:`AlgorithmPreset` (Phase 2 split).

:class:`AlgorithmPreset` (``mimic.config``) is decomposed into typed, composable
sub-configs grouped by concern. The flat attribute surface (``cfg.lr``,
``cfg.eprobe_share`` …) is preserved as a backward-compatible projection: flat
reads/writes route through ``AlgorithmPreset.__getattr__`` / ``__setattr__`` to
the owning component, and construction still accepts flat kwargs (see
:meth:`AlgorithmPreset.__init__`).

Every default is copied **verbatim** from the original flat ``AlgorithmPreset``
so a default ``AlgorithmPreset()`` flattens to a byte-identical dict — guarded
by ``tests/test_algo_registry_bitexact.py`` (the frozen pre-migration snapshot).

The routing table :data:`FLAT_TO_COMPONENT` is built programmatically from the
component dataclasses, so a field added to a component is automatically a valid
flat override; two components claiming the same flat name fails at import time
(fail-loud, spec G6).
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Component dataclasses — grouped by concern (field defaults == old flat cfg).
# ---------------------------------------------------------------------------

@dataclass
class SelectionCfg:
    """L2 / L3 selection axes (task / robot / dynamics / gradient / backend)."""

    task: str = "tracking"
    robot: str = "g1"
    dynamics: str = "learned_wm"      # "learned_wm" | "toy" (exact_sim deferred)
    gradient: str = "direct_bptt"    # "direct_bptt" | "perrow_clip_target"
    backend: str = "eager"           # "eager" | "cuda_graph" | "jax_1gpu"
    layout: str = "1GPU"


@dataclass
class RolloutCfg:
    """Vectorized rollout shape: env count, buffer, imagined horizon, history."""

    num_envs: int = 4096
    buffer_steps: int = 1000
    horizon: int = 32                 # H, imagined BPTT length
    goal_frames: int = 10             # K
    hist: int = 10                    # Hh, observation history (dual: env_cfg authoritative)
    wm_window: int = 8                # k, WM autoregressive window (dual: WMCfg authoritative)
    warmup_steps: int = 64


@dataclass
class UpdateLoopCfg:
    """Training-loop scheduling: iters, update/step ratio, batch sizing."""

    iterations: int = 320_000
    utd: float = 0.4                  # updates per vectorized simulator step
    wm_batches: int = 10
    wm_batch: int = 2048
    pi_batch: int = 4096
    wm_only_iters: int = 500          # policy starts after this many WM-only iters


@dataclass
class OptimizerCfg:
    """Base optimizer knobs (lr / GAE / betas / opt choice / action noise)."""

    lr: float = 2e-4
    gamma: float = 0.99
    lam: float = 0.95                 # GAE lambda
    action_noise: float = 0.1
    pi_beta1: float = 0.9
    wm_opt: str = "adam"              # "adam" | "muon"
    pi_opt: str = "adam"


@dataclass
class LRScheduleCfg:
    """Phase 6 pi-LR ramp + cosine anneal schedule (default-off → bit-exact)."""

    pi_lr_mult: float = 1.0
    lr_decay_iters: int = 250_000     # cosine LR horizon
    lr_decay_ret: float = 0.0         # trigger pi-LR ramp at this return (0 = off)
    lr_decay_len: int = 300           # iters to ramp pi_mult -> 1 after trigger
    lr_decay_by: int = 0              # deadline iter to force trigger at latest (0 = none)
    pi_anneal_len: int = 0            # cosine-anneal pi_mult 1 -> min after ramp (0 = off)
    pi_anneal_min: float = 0.1        # floor of the pi_anneal cosine


@dataclass
class ActionTargetCfg:
    """Phase 3 / Phase 10 B2 action-target (PODS) recipe (default-off → direct)."""

    act_cot_clip: float | None = None  # per-row action-cotangent clip kappa (None: off)
    at_steps: int = 0                  # action-target regression steps/update (0: direct)
    at_delta: float = 0.0              # action-target RMS step size delta
    at_kwin: int = 1                   # PODS ring-buffer window count K
    at_lr: float = 0.0                 # dedicated regression Adam lr (0.0 = reuse opt_pi)
    at_delta_floor: float = 1.0        # cosine-anneal floor for at_delta (1.0 = no anneal)


@dataclass
class CriticCfg:
    """Critic fitting: epochs / minibatches + pre- vs post-transition state."""

    critic_epochs: int = 5
    critic_minibatches: int = 4
    critic_pre_state: bool = True     # fit critic on pre-transition (start) state


@dataclass
class NetworkCfg:
    """World-model architecture widths (also the checkpoint structural signature)."""

    wm_hidden: tuple[int, ...] = (2048, 2048, 2048)
    enc_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    dec_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    wm_structured: bool = False


@dataclass
class EnvRewardCfg:
    """Env / reward toggles + reset behavior + NablaMimic deferred systems."""

    contact_reward: float = 0.0
    fail_reset: float = 0.0
    bin_fix: bool = False
    reset_masked: bool = False        # needs bin_fix
    pi_ref_skip: bool = False
    ref_contact_fix: bool = False
    term_penalty: tuple[float, float, float] | None = None  # (W, DZ0, DTILT0); None = off
    reset_sampling: str = "supermimic"     # "supermimic" | "uniform"
    uniform_over: str = "bins"             # "bins" (1 s) | "frames"
    anchor_to_decoder: bool = False        # route goal anchor-orientation tail to decoder
    enc_hoist: bool = False                # hoist goal encoder off the rollout; needs anchor_to_decoder


@dataclass
class SystemsCfg:
    """Training-time system switches (aug / EMA / compile / clip)."""

    wm_mirror: float = 0.0            # mirror-augmentation share (0 = off)
    pi_ema: float = 0.0               # policy EMA decay (0 = off)
    actor_ema_warmup: bool = False    # warm EMA decay to min(pi_ema, (1+n)/(10+n))
    fused_rot: bool = False           # elementwise 3x3 products (fused by torch.compile)
    batch_goal_enc: bool = False      # encode all H x B policy goals at once
    pi_clip_value: float = 0.1        # element-wise grad clip after norm clip (<=0: off)


@dataclass
class AmpCfg:
    """AMP style-reward setup (default-off → bit-exact non-AMP run).

    Mirrors ``supermimic.amp.AmpCfg`` defaults. ``amp_body_names`` empty means
    "every tracked body except the anchor", resolving to the g1 13-body set; the
    expert clips under ``amp_expert_dir`` must play at the control rate.
    """

    amp_enabled: bool = False
    amp_expert_dir: str | None = None
    amp_body_names: tuple[str, ...] = ()
    amp_anchor_name: str = "torso_link"
    amp_reward_coef: float = 0.1
    amp_task_lerp: float = 0.75
    amp_disc_hidden: tuple[int, ...] = (1024, 512, 256)
    amp_lr: float = 1e-5
    amp_batch: int = 128
    amp_grad_penalty: float = 10.0
    amp_trunk_wd: float = 1e-3
    amp_head_wd: float = 0.1
    amp_grad_clip: float = 1.0


@dataclass
class EprobeCfg:
    """Phase 6 T6 evaluation-guided reset steering (all default-off → inert)."""

    eprobe_active: int = 0            # probe N tiles per sweep (0 = all tiles); needs share > 0
    eprobe_share: float = 0.0         # share of resets to pre-failure windows (0 = off)
    eprobe_tile: int = 300            # frames per probe tile
    eprobe_lead_min: int = 200        # min random lead before the tile start
    eprobe_lead_max: int = 450        # max random lead before the tile start
    eprobe_every: int = 250           # sweep cadence in iterations
    eprobe_start: int = 1250          # first sweep iteration
    eprobe_win: int = 10              # bins (~1 s) before a failure that receive focus resets
    eprobe_decay: float = 0.5         # per-sweep decay of the failure counts
    eprobe_graph: bool = False        # capture the sweep step (perf only) — needs collect_graph
    eprobe_async: int = 0             # run the sweep on a side CUDA stream (needs eprobe_graph)


@dataclass
class PerfSchedCfg:
    """Phase 6 T7 performance scheduling (all default-off → bit-exact)."""

    collect_graph: bool = False       # needs graph_early
    graph_early: bool = False         # capture from iter 0
    overlap_collect: bool = False     # needs collect_graph + reset_masked + no_sync
    overlap_wm: bool = False          # run wm_update concurrent with next policy update
    overlap_critic: bool = False      # needs overlap_wm
    static_compile: bool = False      # torch.compile every subgraph on static shapes
    compile_more: bool = False        # also compile reward/termination/obs/goal
    fused_adam: bool = False          # fused Adam kernel (cuda_graph hard dep)
    no_sync: bool = False             # no host sync in update path (cuda_graph hard dep)
    amp: str = "none"                 # "none" | "bf16"


@dataclass
class LoggingCfg:
    """Logging / runtime / reproducibility knobs (CLI-overridable, not projected)."""

    log_every: int = 50
    seed: int = 0
    max_hours: float | None = None
    motion_dir: str | None = None     # None -> robot spec default
    log_dir: str | None = None        # TensorBoard dir; None -> <run_dir>/tensorboard


@dataclass
class CheckpointCfg:
    """Checkpoint / eval IO (paths stay CLI-only; cadence has algo defaults)."""

    run_dir: str | None = None        # checkpoint + args.json + train_log.csv dir; None = no disk IO
    ckpt: str | None = None           # --play --ckpt: policy weights to evaluate
    resume: str | None = None         # --resume: last.pt to continue training from
    ckpt_every: int | None = None     # save every N iters (None = off)
    ckpt_minutes: float = 3.0         # save every M wall-clock minutes (0 = off)
    ckpt_light: bool = False          # also write eval-only ckpt_%06d.pt alongside last.pt


@dataclass
class EvalCfg:
    """Eval mode switch (play: no DR / obs-noise / push, no auto-reset)."""

    play: bool = False


# ---------------------------------------------------------------------------
# Routing registry: (AlgorithmPreset attribute name) -> component class, in
# declaration order. ``AlgorithmPreset`` carries one field per entry.
# ---------------------------------------------------------------------------
COMPONENTS: tuple[tuple[str, type], ...] = (
    ("selection", SelectionCfg),
    ("rollout", RolloutCfg),
    ("update_loop", UpdateLoopCfg),
    ("optimizer", OptimizerCfg),
    ("lr_schedule", LRScheduleCfg),
    ("action_target", ActionTargetCfg),
    ("critic", CriticCfg),
    ("network", NetworkCfg),
    ("env_reward", EnvRewardCfg),
    ("systems", SystemsCfg),
    ("amp_style", AmpCfg),
    ("eprobe", EprobeCfg),
    ("perf_sched", PerfSchedCfg),
    ("logging", LoggingCfg),
    ("checkpoint", CheckpointCfg),
    ("eval", EvalCfg),
)

# flat field name -> AlgorithmPreset component attribute that owns it.
FLAT_TO_COMPONENT: dict[str, str] = {}
for _attr, _cls in COMPONENTS:
    for _f in dataclasses.fields(_cls):
        if _f.name in FLAT_TO_COMPONENT:
            raise RuntimeError(
                f"config_components: flat field {_f.name!r} is owned by both "
                f"{FLAT_TO_COMPONENT[_f.name]!r} and {_attr!r}"
            )
        FLAT_TO_COMPONENT[_f.name] = _attr
del _attr, _cls, _f

# Component-typed field names on AlgorithmPreset (declaration order preserved).
COMPONENT_ATTRS: tuple[str, ...] = tuple(a for a, _ in COMPONENTS)

# The full set of valid flat field names (== the 96 non-keeper fields; term_overrides
# and env_cfg are top-level keepers on AlgorithmPreset, not routed here).
FLAT_FIELD_NAMES: frozenset[str] = frozenset(FLAT_TO_COMPONENT)


def flat_tuple_field_names() -> frozenset[str]:
    """Flat fields whose type is a tuple (for JSON list<->tuple coercion)."""
    out: set[str] = set()
    for _attr, cls in COMPONENTS:
        for f in dataclasses.fields(cls):
            if "tuple" in str(f.type):
                out.add(f.name)
    return frozenset(out)


def default_component(attr: str):
    """Return a fresh default instance of the component owned by ``attr``."""
    for a, cls in COMPONENTS:
        if a == attr:
            return cls()
    raise KeyError(f"unknown component attribute {attr!r}")

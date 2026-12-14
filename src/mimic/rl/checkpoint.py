"""Checkpoint save / load / resume for the tracking runners (Phase 2).

Pure functions decoupled from any one runner: both ``EagerRunner`` and
``CUDAGraphRunner`` hold the same ``wm`` / ``pi`` / ``critic`` + ``opt_*``
attributes, so they share this module. The on-disk layout mirrors instantTrack /
blinkmimic ``train.py`` (line-isomorphic reference) so old tooling can read the
new ``last.pt``:

* ``last.pt`` (full, resumable): ``wm`` / ``pi`` / ``pi_live`` / ``critic`` /
  ``opt_wm`` / ``opt_pi`` / ``opt_v`` / ``iteration`` / ``wall_time`` /
  ``sim_steps`` / ``args`` / ``pi_avg`` / ``decay_at`` / ``ctrl`` / ``saved_at``.
* ``ckpt_%06d.pt`` (light, eval-only): the subset needed to evaluate a policy
  (``pi`` / ``pi_live`` / ``wm`` / counters / ``args``) — written when
  ``ckpt_light`` is set.

When ``pi_ema>0`` (Phase 6), ``pi`` holds the Polyak-averaged policy (what
eval / play loads), ``pi_live`` holds the live weights (resume continues from
these), and ``pi_avg`` holds the full :class:`AveragedModel` state for resume
(``None`` when ``pi_ema==0``). ``decay_at`` persists the progress-triggered
policy-LR ramp arm point (Phase 6 T4; ``None`` when off or untriggered, and
``None`` for old checkpoints that predate the field). ``ctrl`` persists the
eprobe control state (``ep_fail`` / reset focus / env bin stats) when eprobe
is enabled; ``None`` when eprobe is off and for old checkpoints that predate
the field (Phase 6 T6). ``args`` is the serialized
:class:`AlgorithmPreset`
(json-safe) plus a ``preset_name`` audit field — a checkpoint is self-contained
and rebuildable without the CLI.

Atomic writes (``.tmp`` + ``os.replace``) match the reference so a killed
process never leaves a half-written ``last.pt``.
"""

from __future__ import annotations

import os
import time

import torch

from mimic.config import cfg_from_dict, cfg_to_dict

# ``args`` keys that are audit metadata, not AlgorithmPreset fields — tolerated by
# cfg_from_dict (unknown keys ignored) but listed here for clarity.
_AUDIT_KEYS = ("preset_name",)


def build_ckpt(runner, *, full: bool, it: int, wall_time: float = 0.0) -> dict:
    """Assemble the checkpoint dict for ``runner`` at iteration ``it``.

    ``full=False`` produces the eval-only light subset (no critic / optimizers);
    ``full=True`` produces the resumable ``last.pt`` layout.
    """
    cfg = runner.cfg
    args = cfg_to_dict(cfg)
    args["preset_name"] = getattr(runner, "preset_name", None)
    pi_avg = getattr(runner, "pi_avg", None)
    if pi_avg is not None:
        # "pi" = the Polyak-averaged policy (what eval / play loads); "pi_live" =
        # the live weights (resume continues from these); "pi_avg" = full
        # AveragedModel state (n_averaged + module) for resume. Mirrors
        # instantTrack train.py L1161-1172.
        pi_sd = pi_avg.module.state_dict()
        pi_live_sd = runner.pi.state_dict()
        pi_avg_sd = pi_avg.state_dict()
    else:
        pi_sd = runner.pi.state_dict()
        pi_live_sd = runner.pi.state_dict()
        pi_avg_sd = None
    # Phase 6 (T6): eprobe control state. ``None`` when eprobe is off (default)
    # → the whole subsystem is inert and the checkpoint is bit-exact identical
    # to pre-T6; a dict mirroring instantTrack train.py L1174-1177 when enabled.
    if getattr(runner, "ep_enabled", False):
        env = runner.env
        ctrl = {
            "ep_fail": runner.ep_fail.detach().cpu(),
            "focus_q": env.focus_q.detach().cpu() if env.focus_q is not None else None,
            "focus_share": float(env.focus_share_t) if env.focus_static else float(env.focus_share),
            "env_bins": {
                "bin_G": env.bin_G.detach().cpu(),
                "bin_fail": env.bin_fail.detach().cpu(),
                "bin_w_avg": env.bin_w_avg.detach().cpu(),
            },
        }
    else:
        ctrl = None
    amp = getattr(runner, "amp", None)
    ck: dict = {
        "pi": pi_sd,
        "pi_live": pi_live_sd,               # no EMA -> pi_live equals pi
        "wm": runner.wm.state_dict(),
        "iteration": int(it),
        "wall_time": float(wall_time),
        "sim_steps": int(runner.sim_steps),
        "args": args,
        "pi_avg": pi_avg_sd if full else None,  # light/eval ckpts omit the avg state (ref-compatible)
        "decay_at": getattr(runner, "decay_at", None),  # Phase 6 T4: LR ramp arm point (None = off/old)
        "ctrl": ctrl,                         # Phase 6 T6: eprobe control state (None when off/old)
        "amp": amp.state_dict() if (full and amp is not None) else None,
        "saved_at": time.time(),
    }
    if full:
        ck["critic"] = runner.critic.state_dict()
        ck["opt_wm"] = runner.opt_wm.state_dict()
        ck["opt_pi"] = runner.opt_pi.state_dict()
        ck["opt_v"] = runner.opt_v.state_dict()
    return ck


def save_atomic(obj, path: str) -> None:
    """Write ``obj`` to ``path`` atomically: ``path.tmp`` then ``os.replace``."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_checkpoint(runner, run_dir: str, *, it: int, full: bool,
                    wall_time: float = 0.0, light: bool = False) -> list[str]:
    """Write ``last.pt`` (if ``full``) and/or ``ckpt_%06d.pt`` (if ``light``).

    Returns the list of paths written. Atomic writes; creates ``run_dir``.
    """
    os.makedirs(run_dir, exist_ok=True)
    written: list[str] = []
    if full:
        path = os.path.join(run_dir, "last.pt")
        save_atomic(build_ckpt(runner, full=True, it=it, wall_time=wall_time), path)
        written.append(path)
    if light:
        lpath = os.path.join(run_dir, f"ckpt_{int(it):06d}.pt")
        save_atomic(build_ckpt(runner, full=False, it=it, wall_time=wall_time), lpath)
        written.append(lpath)
    return written


def load_checkpoint(path: str, map_location=None) -> dict:
    """Load a checkpoint dict. ``weights_only=False`` (reference-compatible): the
    ckpt contains dict-of-tensors, which the default weights-only loader rejects.
    Only load checkpoints from a trusted source."""
    return torch.load(path, map_location=map_location, weights_only=False)


def load_into_runner(runner, ck: dict, map_location=None) -> tuple[int, int, float]:
    """Restore net + optimizer state from ``ck`` into ``runner`` (resume path).

    Returns ``(iteration, sim_steps, wall_time)`` so the runner can continue from
    the right point. Optimizer / critic keys are optional (a light ckpt only has
    ``pi`` / ``wm``). Buffer / simulator / RNG state are deliberately NOT restored
    (warm restart, matching the reference).
    """
    ml = map_location or runner.dev
    runner.wm.load_state_dict(ck["wm"])
    # Resume continues from the LIVE policy; "pi" holds the Polyak average (what
    # eval loads), so fall back to it only for checkpoints that predate pi_live.
    # Mirrors instantTrack train.py L253 / L256-262.
    runner.pi.load_state_dict(ck.get("pi_live", ck["pi"]))
    pi_avg = getattr(runner, "pi_avg", None)
    if pi_avg is not None:
        saved_avg = ck.get("pi_avg")
        if saved_avg is not None:
            pi_avg.load_state_dict(saved_avg)
        else:
            # old checkpoint (pre-pi_ema fix): "pi" holds the average; continue
            # the EMA from it with n_averaged=1 (matches instantTrack fallback).
            pi_avg.module.load_state_dict(ck["pi"])
            pi_avg.n_averaged.fill_(1)
    if "critic" in ck:
        runner.critic.load_state_dict(ck["critic"])
    for opt_key, opt in (("opt_wm", runner.opt_wm), ("opt_pi", runner.opt_pi),
                         ("opt_v", runner.opt_v)):
        if opt_key in ck and ck[opt_key] is not None:
            opt.load_state_dict(ck[opt_key])
    it = int(ck.get("iteration", 0))
    sim = int(ck.get("sim_steps", 0))
    wall = float(ck.get("wall_time", 0.0))
    runner.decay_at = ck.get("decay_at")  # Phase 6 T4: restore LR ramp arm point (old ckpts -> None)
    # Phase 6 (T6): restore eprobe control state (instantTrack L1046-1051). Old
    # checkpoints (ctrl missing/None) and eprobe-off runs → no-op. ``ep_fail``
    # only exists on the runner when eprobe is enabled in the current config.
    ctrl = ck.get("ctrl")
    if ctrl is not None:
        env = runner.env
        ep_fail = getattr(runner, "ep_fail", None)
        if ep_fail is not None and ctrl.get("ep_fail") is not None:
            ep_fail.copy_(ctrl["ep_fail"].to(ml))
        fb = ctrl.get("env_bins")
        if fb is not None:
            env.bin_G.copy_(fb["bin_G"].to(ml))
            env.bin_fail.copy_(fb["bin_fail"].to(ml))
            env.bin_w_avg.copy_(fb["bin_w_avg"].to(ml))
        if ctrl.get("focus_q") is not None:
            env.set_focus(ctrl["focus_q"].to(ml), ctrl["focus_share"])
    # AMP (default-off): resume the discriminator / normalizer / optimizer so an
    # AMP run cannot silently continue without its style term. Old checkpoints
    # (amp missing/None) and non-AMP runs → no-op.
    amp = getattr(runner, "amp", None)
    if amp is not None and ck.get("amp") is not None:
        amp.load_state_dict(ck["amp"])
    return it, sim, wall


def structural_signature(cfg) -> tuple:
    """A hashable tuple of the cfg fields that determine network shapes / backend.

    Compared across a resume to reject loading weights into an incompatible
    architecture (spec G6 / AC-6) rather than failing deep inside
    ``load_state_dict`` or silently producing garbage.
    """
    return (
        tuple(cfg.network.wm_hidden),
        tuple(cfg.network.enc_hidden),
        tuple(cfg.network.dec_hidden),
        bool(cfg.network.wm_structured),
        bool(cfg.env_reward.pi_ref_skip),
        bool(cfg.env_reward.anchor_to_decoder),  # Phase 10 B2 / AC-6: goal width +6 when on
        cfg.selection.backend,
        cfg.selection.dynamics,
        cfg.selection.gradient,
        cfg.selection.robot,
        bool(cfg.amp_style.amp_enabled),
        tuple(cfg.amp_style.amp_disc_hidden),
        tuple(cfg.amp_style.amp_body_names),
        cfg.amp_style.amp_anchor_name,
    )


def assert_resume_compatible(cfg, ck: dict) -> None:
    """Raise ``ValueError`` if ``ck``'s serialized config is structurally
    incompatible with the current ``cfg`` (G6: no silent cross-arch resume)."""
    args = ck.get("args")
    if not isinstance(args, dict):
        raise ValueError(
            "resume checkpoint has no serializable 'args' (incompatible / pre-Phase-2 ckpt)"
        )
    ck_cfg = cfg_from_dict({k: v for k, v in args.items() if k not in _AUDIT_KEYS})
    cur, got = structural_signature(cfg), structural_signature(ck_cfg)
    if cur != got:
        raise ValueError(
            "resume checkpoint structure mismatch (G6): current signature "
            f"{cur} != checkpoint signature {got}; cannot resume across different "
            "net widths / backend / dynamics. Train fresh or load a matching ckpt."
        )

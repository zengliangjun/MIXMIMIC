"""``python -m mimic.train`` entry point.

Phase 0 smoke target::

    python -m mimic.train --task tracking --robot g1 --preset supermimic \
        --backend eager --iterations 3 --num_envs 64

    python src/mimic/train.py --task velocity --robot g1 --preset supermimic \
        --backend eager --iterations 3 --num_envs 64  --amp walk

    python src/mimic/train.py --task velocity --robot g1 --preset supermimic \
        --backend eager --iterations 3 --num_envs 64


        "--preset",
        "nablamimic",
        "--iterations",
        "100000",
        "--num_envs",
        "1024",
        "--run_dir",
        "./runs/nablamimic_full",
        "--ckpt_every",
        "5000",
        "--log_every",
        "100",
        "--seed",
        "0",

runs on CPU when CUDA is unavailable (fp32, no crash). To exercise the policy/critic
path within a handful of iterations, pass ``--wm_only_iters 0`` (the SuperMimic
baseline holds policy updates for the first 500 iters).
"""

from __future__ import annotations

import argparse
import os
import os.path as osp
import sys
import time
from pathlib import Path

ROOT_DIR = osp.abspath(osp.join(osp.dirname(__file__), "../.."))
SOURCE_DIR = osp.abspath(osp.join(ROOT_DIR, "src"))
os.chdir(ROOT_DIR)
sys.path.insert(0, SOURCE_DIR)

def _bootstrap_paths() -> None:
    """Make ``src/`` importable before any task import (Phase 5: no instantTrack path injection)."""
    here = Path(__file__).resolve()
    src_dir = here.parent.parent  # .../MIXMIMIC/src
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


def _default_run_dir(task: str, robot: str, preset: str) -> str:
    """Per-instance run dir, mirroring supermimic's ``logs/<task_id>/<timestamp>``.

    ``runs/<task>/<robot>/<preset>/<YYYY-mm-dd_HH-MM-SS>`` keeps every run
    discoverable with a single ``tensorboard --logdir runs/``; no --run_dir or
    --log_dir is needed (TensorBoard defaults to ``<run_dir>/tensorboard``).
    """
    return os.path.join("runs", task, robot, preset, time.strftime("%Y-%m-%d_%H-%M-%S"))


def _build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MIXMIMIC training (Phase 0: tracking/g1, eager backend)")
    p.add_argument("--task", default="tracking")
    p.add_argument("--robot", default="g1")
    p.add_argument("--preset", default="supermimic")
    p.add_argument("--backend", default=None, help="override preset backend (eager in Phase 0)")
    p.add_argument("--dynamics", default=None,
                   help="override preset dynamics (learned_wm|toy; exact_sim is deferred — needs nablaengine)")
    p.add_argument("--gradient", default=None,
                   help="override preset gradient (direct_bptt|perrow_clip_target)")
    p.add_argument("--device", default=None, help="cuda/cpu; default = cuda if available else cpu")
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--num_envs", type=int, default=None)
    p.add_argument("--wm_only_iters", type=int, default=None, help="policy-start iter (0 to train policy immediately)")
    p.add_argument("--wm_opt", default=None, choices=["adam", "muon"], help="override world-model optimizer")
    p.add_argument("--pi_opt", default=None, choices=["adam", "muon"], help="override policy optimizer")
    p.add_argument("--wm_mirror", type=float, default=None, help="mirror-augmentation share in [0,1] (Phase 1b-1)")
    p.add_argument("--fused_adam", action="store_true", default=None,
                   help="fused Adam kernel (cuda_graph capture hard dep; Phase 1b-2)")
    p.add_argument("--no_sync", action="store_true", default=None,
                   help="no host sync in the update path (cuda_graph capture hard dep; Phase 1b-2)")
    p.add_argument("--log_every", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--motion_dir", default=None)
    p.add_argument("--log_dir", default=None,
                   help="TensorBoard event dir (default: <run_dir>/tensorboard)")
    p.add_argument("--run_dir", default=None,
                   help="checkpoint + args.json + train_log.csv output dir "
                        "(default: runs/<task>/<robot>/<preset>/<timestamp>)")
    p.add_argument("--ckpt", default=None,
                   help="with --play: load policy weights from this checkpoint to evaluate")
    p.add_argument("--resume", default=None,
                   help="continue training from this last.pt checkpoint (warm restart)")
    p.add_argument("--ckpt_every", type=int, default=None, help="save a checkpoint every N iterations")
    p.add_argument("--ckpt_minutes", type=float, default=None,
                   help="save a checkpoint every M wall-clock minutes (0 = off)")
    p.add_argument("--ckpt_light", action="store_true", default=None,
                   help="also write eval-only ckpt_*.pt checkpoints alongside last.pt")
    p.add_argument("--play", action="store_true",
                   help="eval mode: no domain randomization / obs noise / push, no auto-reset")

    p.add_argument("--amp", dest="amp_profile", nargs="?", const="default", default=None,
                   metavar="PROFILE",
                   help="enable the AMP style reward from a named profile "
                        "(default: 'default'; list with --list-amp-profiles)")
    p.add_argument("--amp_expert_dir", default=None,
                   help="directory (recursively) of expert .npz clips at the control rate "
                        "(overrides the profile)")
    p.add_argument("--amp_reward_coef", type=float, default=None, help="style reward scale")
    p.add_argument("--amp_task_lerp", type=float, default=None,
                   help="task-reward weight in (1-lerp)*style + lerp*task")
    p.add_argument("--amp_body_names", nargs="+", default=None,
                   help="bodies scored by the discriminator (default: tracked minus anchor)")
    p.add_argument("--amp_anchor_name", default=None,
                   help="anchor body for the relative features (default: torso_link)")
    p.add_argument("--list-amp-profiles", action="store_true",
                   help="print the named AMP profiles and exit")
    p.add_argument("--list-presets", action="store_true", help="print available presets (with deferred flags) and exit")
    return p


def main(argv: list[str] | None = None) -> int:
    _bootstrap_paths()
    args = _build_argparser().parse_args(argv)
    if args.list_presets:
        from mimic.plugins import get_task
        plugin = get_task(args.task, args.robot)
        print("available presets:")
        for name in plugin.list_presets():
            cfg = plugin.get_preset(name)
            deferred = plugin.deferred_flags(name)
            tag = "  (<100% faithful: deferred flags)" if deferred else ""
            print(f"  {name:14s} backend={cfg.selection.backend:10s}{tag}")
            if deferred:
                print(f"{'':16s}deferred -> later phase: {', '.join(deferred)}")
        return 0
    if args.list_amp_profiles:
        from mimic.rl.amp.profiles import amp_profile_overrides, list_amp_profiles
        print("available AMP profiles:")
        for name in list_amp_profiles():
            prof = amp_profile_overrides(name)
            n_bodies = len(prof.get("amp_body_names") or ())
            print(f"  {name:10s} coef={prof.get('amp_reward_coef')} "
                  f"lerp={prof.get('amp_task_lerp')} "
                  f"anchor={prof.get('amp_anchor_name')} "
                  f"bodies={n_bodies or 'auto'} "
                  f"dir={prof.get('amp_expert_dir', '-')}")
        return 0
    overrides = {k: v for k, v in vars(args).items()
                 if v is not None and k in {"iterations", "num_envs", "wm_only_iters", "log_every", "seed",
                                            "motion_dir", "log_dir", "wm_opt", "pi_opt", "wm_mirror",
                                            "fused_adam", "no_sync", "run_dir", "ckpt", "resume",
                                            "ckpt_every", "ckpt_minutes", "ckpt_light",
                                            "dynamics", "gradient",
                                            "amp_expert_dir", "amp_reward_coef",
                                            "amp_task_lerp", "amp_body_names", "amp_anchor_name"}}
    if overrides.get("amp_body_names") is not None:
        overrides["amp_body_names"] = tuple(overrides["amp_body_names"])
    if args.amp_profile is not None:
        # A named profile supplies the base AMP config; explicit --amp_* flags win.
        from mimic.rl.amp.profiles import amp_profile_overrides
        overrides = {**amp_profile_overrides(args.amp_profile), **overrides,
                     "amp_enabled": True}
    elif any(k.startswith("amp_") for k in overrides):
        overrides["amp_enabled"] = True  # --amp_expert_dir etc. imply --amp
    if args.play:
        overrides["play"] = True
    elif args.run_dir is None:
        # No explicit --run_dir: derive the instance dir so a bare CLI invocation
        # still writes checkpoints + TensorBoard. Resume keeps writing into the
        # checkpoint's own run dir; --play writes nothing.
        overrides["run_dir"] = (osp.dirname(osp.abspath(args.resume)) if args.resume
                                else _default_run_dir(args.task, args.robot, args.preset))
    from mimic.assemble import build_runner
    runner = build_runner(preset_name=args.preset, robot=args.robot, task=args.task,
                          backend=args.backend, device=args.device, overrides=overrides)
    return runner.train()


if __name__ == "__main__":
    raise SystemExit(main())

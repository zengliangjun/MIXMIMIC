"""Compatibility layer for reference-project (instantTrack / blinkmimic) checkpoints.

Old checkpoints store a *flat* ``vars(args)`` dict under ``ck["args"]`` (the
argparse namespace of the reference ``train.py``), not a serialized
:class:`AlgorithmPreset`. This module:

* :func:`check_pruned` — faithful port of blinkmimic ``networks.check_pruned``:
  rejects a checkpoint whose run args carry a switch this codebase removed, at a
  non-off value. ``nets_only=True`` checks only the switches that change the
  network architecture — all that is needed to rebuild and evaluate a policy
  (training-only switches are irrelevant for eval).
* :func:`old_args_to_preset` — reverse-maps the known flat argparse keys into an
  :class:`AlgorithmPreset` so an old checkpoint can be rebuilt/evaluated in the
  new framework. Unknown non-critical keys are ignored; a genuinely mismatched
  net width still fails loudly at ``pi.load_state_dict`` (G6, no silent
  degradation).

Per spec §4.5 this is **eval-only** (loading ``pi``); it is not used to resume
training from an old checkpoint.
"""

from __future__ import annotations

from mimic.config import AlgorithmPreset

# --- Faithful port of blinkmimic networks.PRUNED_OFF / PRUNED_NET ----------------
# Removed development switches with their "off" value: a run arg carrying any of
# them at a different value describes a run this code cannot rebuild. PRUNED_NET
# is the subset that changes the networks (enough to reject before loading pi).
PRUNED_OFF: dict = {
    "actor_lam": 1.0, "grad_decay": 1.0, "anchored": False, "demo_replay": False,
    "imag_action_noise": 0.0, "wm_prio": 0.0, "imag_prio": 0.0, "critic_alive": False,
    "critic_prior": False, "critic_grad": 0.0, "critic_ema": 0.0, "lookahead_k": 0,
    "wm_batches_early": 0, "wm_foot_weight": 0.0, "bc_sharp_weight": 0.0, "pi_grad_batch": 0,
    "no_critic": False, "wm_imag_ema": 0.0, "anchor_coef": 0.0, "boot_coef": 1.0,
    "grad_clip_step": 0.0, "det_frac": 0.0, "wm_load": None, "wm_freeze": False,
    "wm_ready": 0.0,
    # these also change the networks (inputs or architecture)
    "wm_pd": False, "pi_arch": "mlp", "pi_fourier": None, "pi_goal_feet": False,
    "wm_contact": 0.0,
}
PRUNED_NET: tuple = ("wm_pd", "pi_arch", "pi_fourier", "pi_goal_feet", "wm_contact")


def check_pruned(flat: dict, *, nets_only: bool = True, what: str = "checkpoint") -> None:
    """Raise ``ValueError`` if ``flat`` uses a removed switch at a non-off value.

    ``nets_only=True`` (default): only the net-architecture switches — sufficient
    to rebuild/evaluate a policy. ``nets_only=False``: also the removed training
    switches (for tools that recompute the training objective).
    """
    keys = PRUNED_NET if nets_only else PRUNED_OFF
    bad = {
        k: flat[k] for k in keys
        if k in flat and flat[k] != PRUNED_OFF[k] and not (PRUNED_OFF[k] is None and not flat[k])
    }
    if bad:
        raise ValueError(f"{what} uses switches that this code does not have: {bad}")


def _parse_widths(v) -> tuple[int, ...]:
    """Parse a widths value that may be a comma-string ('1024,1024,1024'), a tuple,
    or a list into a tuple of ints (reference argparse uses ``type=str``)."""
    if isinstance(v, str):
        return tuple(int(x) for x in v.split(",") if x.strip() != "")
    return tuple(v)


# flat argparse key -> AlgorithmPreset field name (structure + faithful subset).
_FIELD_MAP: dict[str, str] = {
    "lr": "lr", "wm_batches": "wm_batches", "fail_reset": "fail_reset",
    "contact_reward": "contact_reward", "wm_structured": "wm_structured",
    "pi_ref_skip": "pi_ref_skip", "wm_only_iters": "wm_only_iters", "bin_fix": "bin_fix",
    "ref_contact_fix": "ref_contact_fix", "pi_batch": "pi_batch", "pi_lr_mult": "pi_lr_mult",
    "wm_opt": "wm_opt", "pi_opt": "pi_opt", "wm_mirror": "wm_mirror",
    "fused_adam": "fused_adam", "no_sync": "no_sync", "ckpt_light": "ckpt_light",
    "ckpt_every": "ckpt_every", "ckpt_minutes": "ckpt_minutes", "iterations": "iterations",
    "num_envs": "num_envs", "horizon": "horizon", "seed": "seed", "log_every": "log_every",
}
_TUPLE_FIELDS = {"wm_hidden", "enc_hidden", "dec_hidden"}


def old_args_to_preset(flat: dict, *, what: str = "checkpoint") -> AlgorithmPreset:
    """Reverse-map a reference flat-args dict into an AlgorithmPreset (eval-only).

    Calls :func:`check_pruned` (``nets_only``) first so an architecture-incompatible
    old checkpoint is rejected before any weight load. Known keys map to cfg fields;
    tuple width fields are parsed from the reference's comma-string form; unknown
    non-critical keys are ignored; missing fields use cfg defaults.
    """
    check_pruned(flat, nets_only=True, what=what)
    kwargs: dict = {}
    for k, field in _FIELD_MAP.items():
        if k in flat:
            kwargs[field] = flat[k]
    for k in _TUPLE_FIELDS:
        if k in flat:
            kwargs[k] = _parse_widths(flat[k])
    # reference has no --backend; --cuda_graph is a store_true flag selecting it.
    if flat.get("cuda_graph"):
        kwargs["backend"] = "cuda_graph"
    return AlgorithmPreset(**kwargs)

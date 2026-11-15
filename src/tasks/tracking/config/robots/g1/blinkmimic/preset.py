"""blinkmimic algorithm: a direct :class:`AlgorithmPreset` expression.

blinkmimic is a strict subset of instantTrack (``scripts/presets.sh [main]``):
it shares instantTrack's WM / optimizer / reward / eprobe block, but omits the
compile / overlap flags and the pi-LR anneal (they stay at the SuperMimic
component defaults), and sets a shorter ``iterations`` count, a faster
checkpoint cadence (``ckpt_every`` / ``ckpt_minutes``), and ``eprobe_async=20``
with ``eprobe_active`` left at its default 0 (steering disabled).

Only fields that differ from the SuperMimic component defaults are listed.
"""
from __future__ import annotations

from mimic.config import AlgorithmPreset
from tasks.tracking.config.env_cfg import make_default_env_cfg
from tasks.tracking.config.g1.spec import g1_spec


def make_preset() -> AlgorithmPreset:
    """Return a fresh blinkmimic preset."""
    env = make_default_env_cfg(spec=g1_spec())
    return AlgorithmPreset(
        # --- selection ---
        backend="cuda_graph",
        # --- network ---
        wm_hidden=(1024, 1024, 1024),
        wm_structured=True,
        # --- systems ---
        wm_mirror=0.5,
        pi_ema=0.995,
        fused_rot=True,
        # --- optimizer ---
        lr=4e-4,
        pi_opt="muon",
        wm_opt="muon",
        # --- update_loop ---
        pi_batch=2048,
        wm_batches=5,
        wm_only_iters=0,
        iterations=3500,
        # --- lr_schedule ---
        pi_lr_mult=4,
        lr_decay_ret=0.75,
        lr_decay_by=1400,
        # --- env_reward ---
        fail_reset=0.3,
        contact_reward=0.25,
        bin_fix=True,
        reset_masked=True,
        pi_ref_skip=True,
        ref_contact_fix=True,
        # --- perf_sched ---
        fused_adam=True,
        no_sync=True,
        compile_more=True,
        collect_graph=True,
        graph_early=True,
        # --- eprobe ---
        eprobe_share=0.15,
        eprobe_every=125,
        eprobe_start=1000,
        eprobe_decay=0.7,
        eprobe_graph=True,
        eprobe_async=20,
        # --- checkpoint ---
        ckpt_every=100,
        ckpt_light=True,
        ckpt_minutes=0.0,
        # dual-source convergence (env_cfg authoritative)
        num_envs=env.scene.num_envs,
        goal_frames=env.commands.goal_frames,
        hist=env.observations.hist,
        # selection identity
        task="tracking",
        robot="g1",
        dynamics="learned_wm",
        gradient="direct_bptt",
        env_cfg=env,
    )

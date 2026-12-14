"""AMP construction: resolve bodies, load expert clips, build the trainer.

The runtime side reads everything from the algorithm preset's
:class:`mimic.config_components.AmpCfg`; no task package is imported here, so
the same builder serves tracking and velocity. Defaults are g1-shaped (anchor
``torso_link``); an empty ``amp_body_names`` means "every tracked body except
the anchor", matching ``supermimic``'s 13-body set.
"""

from __future__ import annotations

from mimic.rl.amp.experts import load_expert_pairs
from mimic.rl.amp.features import AmpFeatureExtractor
from mimic.rl.amp.trainer import AmpTrainer
from mimicore.motion import CONTROL_DT


def build_amp(cfg, spec, kin, device: str):
    """Build the AMP trainer for an enabled preset, or return ``None``."""
    ac = cfg.amp_style
    if not ac.amp_enabled:
        return None
    if not ac.amp_expert_dir:
        raise ValueError("amp_enabled requires amp_expert_dir (a directory of expert .npz clips)")
    anchor = ac.amp_anchor_name
    bodies = tuple(ac.amp_body_names) or tuple(b for b in spec.tracked_bodies if b != anchor)
    features = AmpFeatureExtractor(kin, tuple(spec.tracked_bodies), bodies, anchor, device)
    experts = load_expert_pairs(
        ac.amp_expert_dir,
        body_names=tuple(kin.body_names),
        amp_body_names=bodies,
        anchor_name=anchor,
        dt=CONTROL_DT,
        device=device,
    )
    trainer = AmpTrainer(ac, features, experts, device)
    print(
        f"[INFO] AMP: {len(experts)} expert clips, feature_dim={features.dim}, "
        f"coef={ac.amp_reward_coef}, lerp={ac.amp_task_lerp}",
        flush=True,
    )
    return trainer

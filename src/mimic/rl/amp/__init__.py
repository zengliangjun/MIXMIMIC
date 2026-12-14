"""AMP (adversarial motion prior): an imagined style reward for the policy rollout.

The style term is not a dual-state reward term — the simulator has no
discriminator — so it is blended into the imagined-rollout reward only:
``(1 - lerp) * style + lerp * task``. The discriminator is fit once per policy
update from replayed transitions against expert ``.npz`` clips.

Default-off: with ``cfg.amp.amp_enabled == False`` no discriminator is built and
the training loop is bit-exact identical to a non-AMP run.
"""

from __future__ import annotations

from mimic.rl.amp.cfg import build_amp
from mimic.rl.amp.discriminator import Discriminator
from mimic.rl.amp.experts import ExpertPairs, load_expert_pairs
from mimic.rl.amp.features import (
    FEATURES_PER_BODY,
    AmpFeatureExtractor,
    body_features,
    feature_dim,
    resolve_body_indexes,
)
from mimic.rl.amp.normalizer import FeatureNormalizer
from mimic.rl.amp.profiles import (
    amp_profile_overrides,
    list_amp_profiles,
    register_amp_profile,
)
from mimic.rl.amp.trainer import AmpTrainer

__all__ = [
    "FEATURES_PER_BODY",
    "AmpFeatureExtractor",
    "AmpTrainer",
    "Discriminator",
    "ExpertPairs",
    "FeatureNormalizer",
    "amp_profile_overrides",
    "body_features",
    "build_amp",
    "feature_dim",
    "list_amp_profiles",
    "load_expert_pairs",
    "register_amp_profile",
    "resolve_body_indexes",
]

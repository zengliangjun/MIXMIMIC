"""Named AMP profiles: ``--amp walk`` instead of six memorized flags.

A profile is a dict of :class:`~mimic.config_components.AmpCfg` field overrides,
so it can carry *every* AMP knob (expert directory, reward scale, task blend,
body set, anchor). Profiles are registered by name at import time and resolved
by the CLI; explicit ``--amp_*`` flags still win over the profile, so a profile
is a base, not a lock-in.

The built-in names mirror ``supermimic``'s G1 asset layout. ``default`` scores
every clip under the expert root, ``walk`` / ``recovery`` score one subset.
Override the root without touching code:

    MIMIC_AMP_EXPERT_DIR=/path/to/g1/amp python -m mimic.train ... --amp walk
"""

from __future__ import annotations

import os
from pathlib import Path

# Default expert root: the sibling ``supermimic`` checkout's G1 AMP assets
# (``.../MIMIC/supermimic/assets/g1/amp``). The directory holds one subfolder
# per motion family (``WalkandRun``, ``Recovery``).
_DEFAULT_ROOT = Path(__file__).resolve().parents[5] / "supermimic" / "assets" / "g1" / "amp"
_AMP_ROOT = Path(os.environ.get("MIMIC_AMP_EXPERT_DIR", str(_DEFAULT_ROOT)))

# Knobs shared by every built-in profile. ``amp_body_names=()`` means "all
# tracked bodies except the anchor" (the g1 13-body discriminator input), so the
# robot-specific body list stays derived rather than duplicated here.
_COMMON: dict[str, object] = {
    "amp_reward_coef": 0.1,
    "amp_task_lerp": 0.75,
    "amp_body_names": (),
    "amp_anchor_name": "torso_link",
}

_AMP_PROFILES: dict[str, dict[str, object]] = {}


def register_amp_profile(name: str, **overrides: object) -> None:
    """Declare (or replace) a named AMP profile from ``AmpCfg`` field overrides."""
    _AMP_PROFILES[name] = {**_COMMON, **overrides}


def list_amp_profiles() -> list[str]:
    """Sorted profile names, for ``--list-amp-profiles`` / error messages."""
    return sorted(_AMP_PROFILES)


def amp_profile_overrides(name: str) -> dict[str, object]:
    """Overrides for ``name``; raises ``KeyError`` listing the known names."""
    if name not in _AMP_PROFILES:
        raise KeyError(
            f"unknown AMP profile {name!r}; available: {list_amp_profiles()} "
            "(pass --amp_expert_dir instead, or set MIMIC_AMP_EXPERT_DIR)"
        )
    return dict(_AMP_PROFILES[name])


# ---- built-in G1 profiles (a task may register more) ----
register_amp_profile("default", amp_expert_dir=str(_AMP_ROOT))
register_amp_profile("walk", amp_expert_dir=str(_AMP_ROOT / "WalkandRun"))
register_amp_profile("recovery", amp_expert_dir=str(_AMP_ROOT / "Recovery"))

"""Layer-3 motion config: the reference-motion library parameters (robot-agnostic).

The :class:`ReferenceMotion` library (``mimicore.motion``) resamples clips to a fixed
control rate and bins them for return-based reset sampling. :class:`MotionCfg` is the
documented single source for those rates; the actual library is built by
``config.runtime.build_runtime`` from the module constants in :mod:`mimicore.motion`,
which are asserted equal here so the two cannot drift apart (Phase 1 will thread
``MotionCfg`` directly into the library constructor).
"""

from __future__ import annotations

from dataclasses import dataclass

from mimicore import motion as _motion


@dataclass
class MotionCfg:
    motion_dir: str | None = None   # None -> robot spec default (spec.motion_dir)
    control_dt: float = 0.02        # 50 Hz control rate (= mimicore.motion.CONTROL_DT)
    bin_frames: int = 50            # 1 s bins for return-based reset sampling
    src_fps: float = 30.0           # source LAFAN1 clip rate (resampled to 1/control_dt)


_MOTION_CFG_DEFAULTS = MotionCfg()
assert _MOTION_CFG_DEFAULTS.control_dt == _motion.CONTROL_DT, "MotionCfg.control_dt must equal mimicore.motion.CONTROL_DT"
assert _MOTION_CFG_DEFAULTS.bin_frames == _motion.BIN_FRAMES, "MotionCfg.bin_frames must equal mimicore.motion.BIN_FRAMES"

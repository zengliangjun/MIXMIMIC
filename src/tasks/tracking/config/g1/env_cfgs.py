"""Layer-2 G1 env config: pin the Unitree G1 robot/sim and assemble a runtime.

Inherits the Layer-1 term set (``tracking_env_cfg.make_base_env_cfg``) and supplies
the G1-specific pieces: the :class:`mimicore.robot.RobotSpec`, the mjlab sim cfg,
and the runtime objects (kinematics / motion / layout / mdp / terms) needed to
construct a :class:`tasks.tracking.rl.env.TrackingSim`.

Phase 5 (A1) note: the stateful simulator-side classes (``DomainRandomizer`` →
``mimicore.dr``, ``ObsPipeline`` → ``mimicore.sensing``) and the ``MDP`` holder
(→ ``tasks.tracking.mdp``, carrying kin / default_q / obs_dim / obs_noise /
critic_extra plus the contact reward branch) are migrated into MIXMIMIC, so the
simulator no longer imports ``instanttrack`` at runtime — verified: ``MIXMIMIC/src``
has zero runtime ``instanttrack`` imports and the CLI no longer injects
``instantTrack/src``. Bit-exactness with the instantTrack reference is guarded by
the oracle equivalence tests (``tests/test_l1_equiv.py`` / ``test_term_duality.py``
/ ``test_scalar_alignment.py``), which keep ``instantTrack/`` on ``PYTHONPATH`` via
``tests/conftest.py`` solely as a numerical baseline, not a runtime dependency.
``mjlab.asset_zoo.robots.unitree_g1`` lacks ``motion_dir`` / ``tracked_bodies``
(R7), so the G1 spec lives in ``tasks.tracking.config.robots.g1.assets.g1_spec``
(cloned
field-for-field from instantTrack as the single source of truth) and resolves its
data assets via ``g1_spec._resolve_data_dir()``.
"""

from __future__ import annotations

import dataclasses

import torch

from mimicore.kinematics import Kinematics
from mimicore.motion import ReferenceMotion
from mimicore.robot import RobotSpec
from mimicore.dr import XiLayout
from tasks.tracking.tracking_env_cfg import TermSet, make_base_env_cfg, make_sim


def g1_spec() -> RobotSpec:
    """The G1 :class:`RobotSpec`, cloned field-for-field from the MIXMIMIC SPEC (R7)."""
    from tasks.tracking.config.robots.g1.assets.g1_spec import SPEC as _SPEC

    return RobotSpec(**{f.name: getattr(_SPEC, f.name) for f in dataclasses.fields(_SPEC)})


def build_g1_runtime(device: str, default_q=None, motion_dir: str | None = None,
                     env_cfg: "TrackingEnvCfg | None" = None, hist: int | None = None):
    """Assemble every object needed to build a G1 tracking env on ``device``.

    Returns ``(spec, kin, motion, layout, mdp, sim_cfg, terms)`` where ``terms`` is
    the Layer-1 :class:`TermSet` (dual-state term dicts). ``mdp`` is the
    :class:`tasks.tracking.mdp.MDP` holder (Phase 5 migrated from instantTrack), used
    by ``ObsPipeline`` and for ``obs_dim`` / ``obs_noise`` / ``critic_extra``.

    ``env_cfg`` (Phase 7) is the single source of truth for the env-side components:

    * ``rewards`` drives **both** reward paths (sim ``terms.cfg`` / imagined
      ``mdp.cfg``); ``terminations`` likewise (``terms.tcfg`` / ``mdp.tcfg``).
    * ``observations`` (T6) drives **both** observation paths: ``obs_cfg.hist`` is
      exposed on ``mdp.obs_cfg`` and is the single value the runner reads for
      ``self.Hh`` (sim obs-history buffer + imagined Policy / sample_starts /
      eprobe); ``obs_cfg.noise`` drives ``spec.sensing``, which both
      ``MDP.obs_noise`` (imagined) and ``ObsPipeline`` (sim) consume.

    Passing fresh instances from ``env_cfg`` avoids the MDP default-arg singleton
    aliasing that would let term-override mutations leak between runners/tests.
    ``None`` falls back to :func:`make_default_env_cfg`, whose defaults equal the
    pre-Phase-7 hardcoded behavior byte-for-byte (so the default runtime is
    bit-exact identical).

    ``hist`` is the legacy ``AlgorithmPreset.hist`` value. It only takes effect when
    ``env_cfg`` is ``None`` (no typed env config supplied) so existing CLI /
    checkpoint ``--hist`` overrides keep working; a provided ``env_cfg`` always wins
    (its ``observations.hist`` is the typed single source). ``motion_dir`` overrides
    the robot spec's default motion directory (CLI ``--motion_dir``); ``None`` uses
    the spec default.
    """
    from tasks.tracking.config.g1.env_cfg import TrackingEnvCfg, make_default_env_cfg
    from tasks.tracking.mdp import MDP

    env_defaulted = env_cfg is None
    if env_cfg is None:
        env_cfg = make_default_env_cfg()
    reward_cfg = env_cfg.rewards
    term_cfg = env_cfg.terminations
    obs_cfg = env_cfg.observations
    # Legacy compat: when no typed env_cfg is supplied, AlgorithmPreset.hist is the
    # source for the obs history length. The typed env_cfg.observations.hist wins
    # when env_cfg is provided (single source: runner reads mdp.obs_cfg.hist).
    if env_defaulted and hist is not None and hist != obs_cfg.hist:
        obs_cfg = dataclasses.replace(obs_cfg, hist=hist)

    spec = g1_spec()
    # Single source for sensing noise on BOTH paths: MDP.obs_noise (imagined) and
    # ObsPipeline (sim, reads robot.sensing) both derive from spec.sensing, so drive
    # spec.sensing from obs_cfg.noise. No-op at the default (obs_cfg.noise ==
    # spec.sensing) -> pre-Phase-7 behavior byte-for-byte.
    if obs_cfg.noise != spec.sensing:
        spec = dataclasses.replace(spec, sensing=obs_cfg.noise)
    kin = Kinematics(spec, device)
    motion = ReferenceMotion.from_dir(motion_dir or spec.motion_dir, spec, kin, device)
    layout = XiLayout(spec, device)
    if default_q is None:
        default_q = torch.tensor(spec.default_joint_pos_list(), device=device, dtype=torch.float32)
    mdp = MDP(kin, motion, default_q, layout.dim, spec.sensing, cfg=reward_cfg, tcfg=term_cfg)
    mdp.obs_cfg = obs_cfg
    sim_cfg = make_sim(spec)
    terms: TermSet = make_base_env_cfg(kin, default_q, cfg=reward_cfg, tcfg=term_cfg)
    return spec, kin, motion, layout, mdp, sim_cfg, terms

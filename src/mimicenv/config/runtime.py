"""Layer-2 runtime assembly: build every object needed for a tracking env (robot-agnostic).

Given a :class:`mimicenv.robot.RobotSpec`, assembles the runtime objects
(kinematics / motion / layout / mdp / sim_cfg / terms) needed to construct a
:class:`mimicenv.env.TrackingSim`. It inherits the term set from
:func:`mimicenv.config.term_set.make_term_set`; a robot-specific adapter (e.g.
:func:`tasks.tracking.config.g1.spec.build_g1_runtime`) supplies the spec.

Phase 5 (A1) note: the stateful simulator-side classes (``DomainRandomizer`` →
``mimicenv.dr``, ``ObsPipeline`` → ``mimicenv.sensing``) and the ``MDP`` holder
(→ ``mimicenv.mdp``, carrying kin / default_q / obs_dim / obs_noise /
critic_extra plus the contact reward branch) are migrated into MIXMIMIC, so the
simulator no longer imports ``instanttrack`` at runtime. Bit-exactness with the
instantTrack reference is guarded by the oracle equivalence tests
(``tests/test_l1_equiv.py`` / ``test_term_duality.py`` /
``test_scalar_alignment.py``).
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import torch

from mimicenv.config.term_set import TermSet, make_sim, make_term_set
from mimicenv.dr import XiLayout
from mimicenv.robot import RobotSpec
from mimicore.kinematics import Kinematics
from mimicore.motion import ReferenceMotion

if TYPE_CHECKING:
    from mimicenv.config.env_cfg import TrackingEnvCfg


def build_runtime(spec: RobotSpec, device: str, default_q=None,
                  motion_dir: str | None = None,
                  env_cfg: "TrackingEnvCfg | None" = None, hist: int | None = None):
    """Assemble every object needed to build a tracking env on ``device`` from ``spec``.

    Returns ``(spec, kin, motion, layout, mdp, sim_cfg, terms)`` where ``terms`` is
    the Layer-1 :class:`TermSet` (dual-state term dicts). ``mdp`` is the
    :class:`mimicenv.mdp.MDP` holder (Phase 5 migrated from instantTrack), used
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
    ``None`` falls back to :func:`make_default_env_cfg` populated from ``spec``, so
    the default runtime stays bit-exact for any robot.

    ``hist`` is the legacy ``AlgorithmPreset.hist`` value. It only takes effect when
    ``env_cfg`` is ``None`` (no typed env config supplied) so existing CLI /
    checkpoint ``--hist`` overrides keep working; a provided ``env_cfg`` always wins
    (its ``observations.hist`` is the typed single source). ``motion_dir`` overrides
    the robot spec's default motion directory (CLI ``--motion_dir``); ``None`` uses
    the spec default.
    """
    from mimicenv.config.env_cfg import make_default_env_cfg
    from mimicenv.mdp import MDP

    env_defaulted = env_cfg is None
    if env_cfg is None:
        env_cfg = make_default_env_cfg(spec=spec)
    reward_cfg = env_cfg.rewards
    term_cfg = env_cfg.terminations
    obs_cfg = env_cfg.observations
    # Legacy compat: when no typed env_cfg is supplied, AlgorithmPreset.hist is the
    # source for the obs history length. The typed env_cfg.observations.hist wins
    # when env_cfg is provided (single source: runner reads mdp.obs_cfg.hist).
    if env_defaulted and hist is not None and hist != obs_cfg.hist:
        obs_cfg = dataclasses.replace(obs_cfg, hist=hist)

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
    terms: TermSet = make_term_set(kin, default_q, cfg=reward_cfg, tcfg=term_cfg)
    return spec, kin, motion, layout, mdp, sim_cfg, terms

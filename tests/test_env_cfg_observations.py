"""T6: ObservationsCfg wiring (hist / noise converge to a single source).

Guards AC-6: ``env_cfg.observations`` is the single source for both observation
paths — ``hist`` drives the runner's ``self.Hh`` (sim obs-history buffer +
imagined Policy / sample_starts / eprobe) via ``mdp.obs_cfg.hist``; ``noise``
drives ``spec.sensing``, which both ``MDP.obs_noise`` (imagined) and
``ObsPipeline`` (sim) consume. Defaults equal the pre-Phase-7 behavior
byte-for-byte (guarded by ``test_scalar_alignment``).
"""
from __future__ import annotations

import pytest
import torch

from mimic.assemble import build_runner
from mimicore.sensing import SensingCfg, obs_noise
from tasks.tracking.config.g1 import build_g1_runtime
from tasks.tracking.config.g1.env_cfg import ObservationsCfg, TrackingEnvCfg, make_default_env_cfg

dev = "cuda" if torch.cuda.is_available() else "cpu"

_TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=16, buffer_steps=128,
)


# --- TR-6.1: default ObservationsCfg == current behavior; default runtime bit-exact ---
def test_default_observations_cfg_matches_current():
    obs = make_default_env_cfg().observations
    assert obs.hist == 10  # == AlgorithmPreset.hist default
    assert obs.noise == SensingCfg()  # SuperMimic Table A.1, == spec.sensing default


def test_default_runtime_obs_is_bit_exact():
    # env_cfg=None path == explicit-default path on every obs-relevant tensor.
    spec_n, _, _, _, mdp_n, _, _ = build_g1_runtime(dev)
    spec_d, _, _, _, mdp_d, _, _ = build_g1_runtime(dev, env_cfg=make_default_env_cfg())
    assert mdp_n.obs_cfg.hist == 10
    assert mdp_d.obs_cfg.hist == 10
    assert spec_n.sensing == SensingCfg()
    assert spec_d.sensing == SensingCfg()
    # sensing noise unchanged at the default -> spec identity preserved (no replace)
    J = mdp_n.num_j
    assert torch.equal(mdp_n.obs_noise.cpu(), obs_noise(SensingCfg(), J))
    assert torch.equal(mdp_n.obs_noise, mdp_d.obs_noise)
    assert mdp_n.obs_dim == mdp_d.obs_dim


# --- TR-6.2 hist: typed env_cfg.observations.hist is the single source (both paths) ---
def test_hist_override_reaches_mdp_obs_cfg():
    _, _, _, _, mdp, _, _ = build_g1_runtime(
        dev, env_cfg=TrackingEnvCfg(observations=ObservationsCfg(hist=7)))
    assert mdp.obs_cfg.hist == 7


def test_legacy_hist_compat_when_env_cfg_none():
    # No typed env_cfg -> AlgorithmPreset.hist (passed as hist=) is honored.
    _, _, _, _, mdp, _, _ = build_g1_runtime(dev, hist=7)
    assert mdp.obs_cfg.hist == 7


def test_hist_via_runner_drives_buffer_and_policy():
    env = TrackingEnvCfg(observations=ObservationsCfg(hist=7))
    runner = build_runner(preset_name="supermimic", backend="eager", device="cpu",
                          overrides={**_TINY, "env_cfg": env})
    # single source mdp.obs_cfg.hist -> runner.Hh -> sim buffer + imagined policy
    assert runner.Hh == 7
    assert runner.mdp.obs_cfg.hist == 7
    assert runner.obs_hist.shape[1] == 7          # sim obs-history buffer
    assert runner.pi.hist == 7                     # imagined policy encoder


def test_typed_env_cfg_hist_wins_over_legacy_hist():
    # env_cfg provided (hist=7) must win over c.hist=20.
    env = TrackingEnvCfg(observations=ObservationsCfg(hist=7))
    runner = build_runner(preset_name="supermimic", backend="eager", device="cpu",
                          overrides={**_TINY, "env_cfg": env, "hist": 20})
    assert runner.Hh == 7
    assert runner.mdp.obs_cfg.hist == 7


def test_legacy_hist_via_runner_when_env_cfg_none():
    # c.hist override with env_cfg=None (default) -> Hh reflects c.hist.
    runner = build_runner(preset_name="supermimic", backend="eager", device="cpu",
                          overrides={**_TINY, "hist": 7})
    assert runner.Hh == 7
    assert runner.mdp.obs_cfg.hist == 7


# --- TR-6.2 hist: flat --hist override converges into the populated env_cfg (AC-9) ---
@pytest.mark.parametrize("name", ["supermimic", "nablamimic"])
def test_flat_hist_override_syncs_into_populated_env_cfg(name):
    # Migrated algos carry a populated env_cfg; the runner reads hist from
    # env_cfg.observations.hist (not the flat field). with_overrides must sync a
    # flat --hist override into env_cfg or it is silently dropped — a behavior
    # change vs. pre-migration (AC-9: override behavior unchanged). Covered for
    # both the baseline (supermimic) and an algo with non-trivial overrides
    # (nablamimic) to prove the sync is algo-independent.
    from tasks.tracking.config.robots.g1 import registry

    cfg = registry.assemble_algo(name)
    assert cfg.env_cfg is not None and cfg.env_cfg.observations.hist == 10
    over = cfg.with_overrides(hist=7)
    assert over.hist == 7
    assert over.env_cfg.observations.hist == 7   # synced into the runtime source
    # original preset (and its env_cfg) not mutated
    assert cfg.hist == 10
    assert cfg.env_cfg.observations.hist == 10


@pytest.mark.parametrize("name", ["supermimic", "nablamimic"])
def test_env_cfg_override_wins_over_flat_hist_in_with_overrides(name):
    # Precedence: when env_cfg is explicitly overridden it is authoritative; the
    # flat hist must not be synced into it (which would clobber the typed choice).
    from tasks.tracking.config.robots.g1 import registry

    cfg = registry.assemble_algo(name)
    env = TrackingEnvCfg(observations=ObservationsCfg(hist=5))
    over = cfg.with_overrides(env_cfg=env, hist=20)
    assert over.env_cfg.observations.hist == 5   # env_cfg wins; flat hist=20 ignored


# --- TR-6.2 noise: env_cfg.observations.noise drives spec.sensing on BOTH paths ---
def test_noise_override_drives_spec_and_mdp():
    custom = SensingCfg(noise_joint_pos=0.05)  # default is 0.01
    env = TrackingEnvCfg(observations=ObservationsCfg(noise=custom))
    spec, _, _, _, mdp, _, _ = build_g1_runtime(dev, env_cfg=env)
    # spec.sensing replaced -> ObsPipeline (sim path) reads the custom noise
    assert spec.sensing.noise_joint_pos == 0.05
    # mdp.obs_noise (imagined path) recomputed from the custom sensing
    J = mdp.num_j
    assert torch.equal(mdp.obs_noise.cpu(), obs_noise(custom, J))
    # differs from the default noise tensor (override is not ignored)
    assert not torch.equal(mdp.obs_noise.cpu(), obs_noise(SensingCfg(), J))

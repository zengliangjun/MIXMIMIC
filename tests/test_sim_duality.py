"""S3 gate: the rerouted TrackingSim labels transitions via eval_terms, identically
to the instantTrack oracle (MDP.reward / termination / obs) on the SAME state.

Design note: the MuJoCo-Warp physics step is not guaranteed bit-reproducible across
two independently-constructed simulator instances on CPU (~1e-7 run-to-run variance
in FK after reset, which cascades), so we do NOT compare two sim instances
bit-exact. Instead we take the NEW env's own simulated S1 (eval_mode disables
auto-reset, so ``env.state()`` right after ``step`` is exactly the S1 the labelling
saw) and compare its reward / termination / observation against the oracle MDP on
that identical S1. The labelling is a pure function of S (proven bit-exact in
``test_term_duality``), so this is fully deterministic and proves the step_core /
observe wiring routes through ``eval_terms`` correctly.

Tolerances per docs/02_module_spec.md §7.1: per-term reward, termination and
observation are bit-exact; the reward *aggregate* is fp32 (2e-5) because
``aggregate_reward`` folds CONTROL_DT into the penalty weights while the oracle
multiplies the whole sum by CONTROL_DT (algebraically equal, fp32 order differs).
"""

import torch

import tasks.tracking.rl.env as new_env
from tasks.tracking.config.g1 import build_g1_runtime
from tasks.tracking.mdp import rewards as R

dev = "cuda" if torch.cuda.is_available() else "cpu"

assert_close = lambda x, y: torch.testing.assert_close(x, y, rtol=0.0, atol=0.0)  # noqa: E731
assert_close_fp32 = lambda x, y: torch.testing.assert_close(x, y, rtol=2e-5, atol=2e-5)  # noqa: E731


def _make_env(num_envs, seed, **kw):
    spec, kin, motion, layout, mdp, sim_cfg, terms = build_g1_runtime(dev)
    torch.manual_seed(seed)
    env = new_env.TrackingSim(sim_cfg, num_envs, spec, motion, mdp, dev, terms=terms, **kw)
    return env, mdp, spec


def test_tracking_sim_step_labelling_matches_oracle():
    """step_core's reward/termination on the env's own S1 equals the oracle MDP."""
    env, mdp, spec = _make_env(8, seed=2024, eval_mode=True, reset_noise=False, randomize=False)
    a = torch.zeros(8, spec.num_joints, device=dev)

    out = env.step(a)
    # eval_mode skips auto-reset, so the sim is still in the post-step state S1 that
    # the labelling used (step_core computes S1 = state() right after the physics loop).
    S1 = env.state()
    f1 = env.f            # == out["f"] + 1
    a_prev = out["a_prev"]
    xi = out["xi"]

    r_orig, terms_orig = mdp.reward(S1, f1, a, a_prev, terms=True)
    term_orig = mdp.termination(S1, f1)

    # per-term logged reward dict is bit-exact (pure function of S1)
    assert set(out["terms"]) == set(terms_orig)
    for k in terms_orig:
        assert_close(out["terms"][k], terms_orig[k])
    # termination is bit-exact
    assert_close(out["term"], term_orig)
    # transition bookkeeping is self-consistent
    assert_close(out["f"] + 1, f1)
    # aggregate reward: fp32 summation-order difference (spec §7.1)
    assert_close_fp32(out["r"], r_orig)


def test_tracking_sim_observe_matches_oracle():
    """observe() (noise-free path) on the env's own state equals the oracle MDP.obs."""
    env, mdp, spec = _make_env(8, seed=7, eval_mode=True, reset_noise=False, randomize=False)
    S = env.state()
    o_new = env.observe()
    o_orig = mdp.obs(S, env.a_prev, env.xi, env.f)
    assert_close(o_new, o_orig)


def test_tracking_sim_smoke_training_path():
    """The rerouted env runs the full training path (DR / obs noise / bins) without crashing."""
    env, mdp, spec = _make_env(16, seed=99)  # default: randomize=True, reset_noise=True
    for _ in range(3):
        a = torch.randn(16, spec.num_joints, device=dev)
        out = env.step(a)
        assert out["r"].shape == (16,)
        assert torch.isfinite(out["r"]).all()
        # per-step reward is bounded by the paper's MAX_STEP_REWARD (up to fp noise)
        assert (out["r"] <= R.MAX_STEP_REWARD + 1e-3).all()
    o = env.observe()
    assert o.shape[0] == 16
    assert torch.isfinite(o).all()

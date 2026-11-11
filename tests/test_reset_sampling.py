"""Phase 10 T4 / AC-4: reset_sampling / uniform_over toggle (env.sample_frames).

Pure helpers (TR-4.1 / TR-4.2):
  * ``_supermimic_bin_probs`` reproduces the pre-Phase-10 hardcoded mix
    element-wise, so the default no-op path cannot drift.
  * ``_uniform_frame_probs`` is a uniform distribution over valid frames
    (``f < clip_end[clip_id[f]]``): sum 1, equal nonzero on valid, zero elsewhere,
    no softmax / ``bin_G`` / history term.
Integration: a real runner wires the preset knobs onto the env; supermimic/bins
keeps advancing ``bin_w_avg`` (legacy behavior), while uniform/frames samples
only valid frames and never touches the bin stats.
"""

from __future__ import annotations

from types import SimpleNamespace

import torch

from mimic.assemble import build_runner
from tasks.tracking.rl.env import TrackingSim

_TINY = dict(
    num_envs=4, iterations=1, wm_only_iters=0, log_every=1,
    pi_batch=64, wm_batch=64, wm_batches=1, warmup_steps=8, buffer_steps=128,
)


def _runner(preset, **extra):
    return build_runner(preset_name=preset, backend="eager", device="cpu",
                        overrides={**_TINY, **extra})


def _fake_motion():
    """Two clips of 5 frames each; clip_end = last frame of each clip."""
    return SimpleNamespace(
        num_frames=10,
        clip_id=torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1]),
        clip_end=torch.tensor([4, 9]),
    )


# ---------------------------------------------------------------- TR-4.1
def test_supermimic_bin_probs_matches_hardcoded_expression():
    num_bins = 5
    bin_G = torch.tensor([0.0, 1.0, -2.0, 0.5, 0.0])
    G_max = 3.0
    bin_w_avg = torch.tensor([0.1, 0.2, 0.3, 0.25, 0.15])
    out = TrackingSim._supermimic_bin_probs(num_bins, bin_G, G_max, bin_w_avg)
    soft = torch.softmax(-25.0 * bin_G / G_max, 0)
    expected = 0.5 / num_bins + 0.4 * soft + 0.1 * bin_w_avg / bin_w_avg.sum()
    assert torch.equal(out, expected)


def test_supermimic_bin_probs_default_init_is_uniform():
    """At init bin_G=0 and bin_w_avg=1/num_bins → every bin gets 1/num_bins."""
    num_bins = 6
    bin_G = torch.zeros(num_bins)
    G_max = 2.0
    bin_w_avg = torch.full((num_bins,), 1.0 / num_bins)
    out = TrackingSim._supermimic_bin_probs(num_bins, bin_G, G_max, bin_w_avg)
    assert torch.allclose(out, torch.full((num_bins,), 1.0 / num_bins))


# ---------------------------------------------------------------- TR-4.2
def test_uniform_frame_probs_is_uniform_over_valid_frames():
    motion = _fake_motion()
    probs = TrackingSim._uniform_frame_probs(motion)
    valid = torch.arange(motion.num_frames) < motion.clip_end[motion.clip_id]
    # frames 4 and 9 are the last frame of their clip → invalid → zero prob
    assert probs.shape == (motion.num_frames,)
    assert abs(probs.sum().item() - 1.0) < 1e-6
    assert torch.equal(probs == 0, ~valid)
    nz = probs[probs > 0]
    assert len(nz) == int(valid.sum())
    assert torch.allclose(nz, torch.full_like(nz, 1.0 / valid.sum()))


def test_uniform_frame_probs_has_no_bin_stat_dependency():
    """The helper takes only `motion` — no bin_G / bin_w_avg / G_max can enter."""
    import inspect

    sig = inspect.signature(TrackingSim._uniform_frame_probs)
    assert list(sig.parameters) == ["motion"]


def _perturb_bin_w_avg(e):
    """Make bin_w_avg non-uniform so the EMA target (soft, uniform at init)
    differs from it — otherwise the 0.999/0.001 update is numerically invisible."""
    pert = torch.rand(e.motion.num_bins, device=e.device) + 0.01
    e.bin_w_avg.copy_(pert / pert.sum())


# ---------------------------------------------------------------- integration
def test_env_wires_preset_knobs_and_supermimic_path_advances_bin_stats():
    r = _runner("supermimic")  # defaults: reset_sampling=supermimic, uniform_over=bins
    e = r.env
    assert e.reset_sampling == "supermimic"
    assert e.uniform_over == "bins"
    _perturb_bin_w_avg(e)
    before = e.bin_w_avg.clone()
    e.sample_frames(e.N, gate=None)
    # legacy behavior: the EMA bin_w_avg advances on a sample
    assert not torch.equal(e.bin_w_avg, before)


def test_uniform_frames_path_samples_only_valid_frames_and_skips_bin_stats():
    r = _runner("supermimic", reset_sampling="uniform", uniform_over="frames")
    e = r.env
    assert e.reset_sampling == "uniform"
    assert e.uniform_over == "frames"
    m = e.motion
    _perturb_bin_w_avg(e)
    before = e.bin_w_avg.clone()
    torch.manual_seed(0)
    f, bins = e.sample_frames(4000)
    # bin stats are never touched on the uniform/frames path
    assert torch.equal(e.bin_w_avg, before)
    # every sampled frame is valid (at least one step left in its clip)
    assert (f < m.clip_end[m.clip_id[f]]).all()
    # returned bins is the frame->bin mapping
    assert torch.equal(bins, m.frame_bin[f])

"""Pure event-side helpers (reset-bin statistics), extracted from instantTrack ``env.py``.

The simulator's return-based reset sampling (SuperMimic Appendix D.1) maintains
per-bin statistics ``bin_G`` (discounted return estimate) and ``bin_w_avg`` (running
reset distribution). The EMA updates of those statistics are pure tensor functions
(no simulator state) — extracted here so they can be unit-tested and reused by any
runner backend. ``TrackingSim.reset`` / ``sample_frames`` stay in the env layer.
"""

from __future__ import annotations

import torch


def bin_ema(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, old: float) -> torch.Tensor:
    """EMA update of per-bin statistics with possibly repeated bin indices: the samples of a bin are
    averaged first, then one EMA step is taken for every bin that received at least one sample."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x)
    cnt = torch.zeros_like(stat).index_add_(0, bins, torch.ones_like(x))
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)


def bin_ema_w(stat: torch.Tensor, bins: torch.Tensor, x: torch.Tensor, wt: torch.Tensor, old: float) -> torch.Tensor:
    """Like :func:`bin_ema`, but only the samples with ``wt > 0`` contribute (others weight 0): fixed-size,
    no host-side selection (used by the masked reset path)."""
    sums = torch.zeros_like(stat).index_add_(0, bins, x * wt)
    cnt = torch.zeros_like(stat).index_add_(0, bins, wt)
    return torch.where(cnt > 0, old * stat + (1 - old) * sums / cnt.clamp(min=1), stat)

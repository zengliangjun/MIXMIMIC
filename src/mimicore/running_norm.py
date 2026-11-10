"""Running mean/std normalizer, updated from data without gradients, frozen after ``max_count``.

Moved from instantTrack ``networks.py`` (where it was embedded next to the world model).
The only change: the module-global class attribute ``RunningNorm.no_sync`` is replaced by
an instance constructor parameter ``no_sync`` (default ``False``), eliminating the global
singleton. The numerics are byte-identical on either path.

``no_sync=True`` selects the GPU-side freeze (``torch.where``) used in distributed sync;
the eager path keeps it ``False`` (host-side freeze).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RunningNorm(nn.Module):
    """Running mean/std normalizer; updated from data without gradients, frozen after ``max_count``."""

    def __init__(self, dim: int, max_count: float = 2e8, eps: float = 1e-2, no_sync: bool = False):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.zeros(()))
        self.max_count, self.eps = max_count, eps
        self.no_sync = no_sync

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        x = x.reshape(-1, x.shape[-1]).float()
        if not self.no_sync and self.count >= self.max_count:
            return
        n = x.shape[0]
        m, v = x.mean(0), x.var(0, unbiased=False)
        tot = self.count + n
        delta = m - self.mean
        mean = self.mean + delta * n / tot
        var = (self.var * self.count + v * n + delta**2 * self.count * n / tot) / tot
        if self.no_sync:
            live = self.count < self.max_count
            self.mean.copy_(torch.where(live, mean, self.mean))
            self.var.copy_(torch.where(live, var, self.var))
            self.count.copy_(torch.where(live, tot, self.count))
        else:
            self.mean.copy_(mean)
            self.var = var
            self.count = tot

    def forward(self, x):
        return (x - self.mean) / torch.sqrt(self.var + self.eps**2)

    def std(self):
        return torch.sqrt(self.var + self.eps**2)

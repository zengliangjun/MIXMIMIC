"""Phase 1b-2 (AC-6): RunningNorm no_sync capture path is numerically faithful to eager.

The cuda_graph capture path runs RunningNorm with ``no_sync=True`` so ``update()`` never
does a host read: accumulation freezes on the device via ``torch.where`` once
``count >= max_count``. The numerics must be byte-identical to the eager
(``no_sync=False``) path, and both must freeze after ``max_count``.
"""

from __future__ import annotations

import torch

from mimicore.running_norm import RunningNorm


def test_no_sync_matches_eager_numerics():
    torch.manual_seed(0)
    rn_eager = RunningNorm(4, no_sync=False)
    rn_sync = RunningNorm(4, no_sync=True)
    for _ in range(50):
        x = torch.randn(8, 4)
        rn_eager.update(x)
        rn_sync.update(x)
    # byte-identical accumulation (verified torch.equal, not just allclose)
    assert torch.equal(rn_eager.mean, rn_sync.mean)
    assert torch.equal(rn_eager.var, rn_sync.var)
    assert torch.equal(rn_eager.count, rn_sync.count)
    assert float(rn_sync.count) == 400.0
    x = torch.randn(3, 4)
    assert torch.equal(rn_eager(x), rn_sync(x))
    assert torch.equal(rn_eager.std(), rn_sync.std())


def test_no_sync_freezes_after_max_count_on_device():
    max_count = 100
    rn = RunningNorm(3, max_count=max_count, no_sync=True)
    x = torch.randn(50, 3)
    rn.update(x)
    rn.update(x)  # count reaches max_count
    m_before, v_before = rn.mean.clone(), rn.var.clone()
    assert float(rn.count) == max_count
    # a further update must not change anything: device-side torch.where freeze,
    # no host early-return (so it is safe to call inside a captured graph).
    rn.update(x)
    assert torch.equal(m_before, rn.mean)
    assert torch.equal(v_before, rn.var)
    assert float(rn.count) == max_count  # frozen at 100, not 150


def test_eager_path_freezes_after_max_count():
    max_count = 100
    rn = RunningNorm(3, max_count=max_count, no_sync=False)
    x = torch.randn(50, 3)
    rn.update(x)
    rn.update(x)  # count reaches max_count
    m_before, v_before = rn.mean.clone(), rn.var.clone()
    rn.update(x)
    assert torch.equal(m_before, rn.mean)
    assert torch.equal(v_before, rn.var)
    assert float(rn.count) == max_count

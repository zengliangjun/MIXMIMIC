"""MuonAdam self-test contract (ported verbatim in logic from blinkmimic.optim.check).

Verified against MIXMIMIC's own Policy:
  1. param split: hidden matrices of the given MLPs go to Muon, everything else to Adam;
  2. capturable (device-tensor LR) step matches the plain one (eagerly and inside a CUDA graph),
     against the noise-floor yardstick of plain MuonAdam under a 1e-6 relative LR perturbation
     (Muon orthogonalizes in bf16, so it is not bit-exact across a few steps);
  3. a gated step with ok=True is bitwise equal to a plain step, and ok=False leaves the
     parameters and all optimizer state unchanged (also as a CUDA-graph replay).
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn

from mimicore.optim import MuonAdam
from tasks.tracking.rl.nets import Policy

dev = "cuda" if torch.cuda.is_available() else "cpu"


def test_param_split_muon_vs_adam():
    torch.manual_seed(0)
    pi = Policy(20, 30, 5, hist=3, enc_hidden=(64, 32, 16), dec_hidden=(64, 32, 16))
    oa = MuonAdam(pi, [pi.enc, pi.dec], lr=1e-3, fused=False)
    n_muon = sum(len(g["params"]) for g in oa.muon.param_groups)
    n_adam = sum(len(g["params"]) for g in oa.adam.param_groups)
    assert n_muon == 4
    assert n_muon + n_adam == len(list(pi.parameters()))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="capturable + CUDA-graph contract needs CUDA")
def test_capturable_equals_plain_and_graph_replay():
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    pis = [Policy(20, 30, 5, hist=3, enc_hidden=(64, 48, 16), dec_hidden=(64, 32, 16)).to(dev) for _ in range(4)]
    for q in pis[1:]:
        q.load_state_dict(pis[0].state_dict())
    init = [p.detach().clone() for p in pis[0].parameters()]
    mk = lambda q, cap: MuonAdam(q, [q.enc, q.dec], lr=1e-3, capturable=cap)  # noqa: E731
    opts = [mk(pis[0], False), mk(pis[1], True), mk(pis[2], True), mk(pis[3], False)]
    xo, xg = torch.randn(256, 3, 20, device=dev), torch.randn(256, 30, device=dev)
    lrs = [1e-3 * (1 - 0.02 * i) for i in range(20)]

    def stepf(k):
        opts[k].zero_grad(set_to_none=True)
        (pis[k](xo, xg) ** 2).mean().backward()
        opts[k].step()

    graph = None
    for i, lr in enumerate(lrs):
        for k in range(4):
            lr_k = lr * (1 + 1e-6) if k == 3 else lr
            for gr in opts[k].param_groups:
                gr["lr"].fill_(lr_k) if torch.is_tensor(gr["lr"]) else gr.__setitem__("lr", lr_k)
        stepf(0), stepf(1), stepf(3)
        if i < 3:  # warm-up on a side stream, then capture on the next step and replay
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                stepf(2)
            torch.cuda.current_stream().wait_stream(side)
        else:
            if graph is None:
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    stepf(2)
            graph.replay()

    def rel(k):  # max over tensors of |p_0 - p_k| / |total change of p_0|
        return max(float((p.detach() - q.detach()).norm() / (p.detach() - p0).norm().clamp(min=1e-12))
                   for p, q, p0 in zip(pis[0].parameters(), pis[k].parameters(), init))

    floor = rel(3)  # noise floor: plain MuonAdam under a 1e-6 relative LR perturbation
    assert rel(1) < max(3 * floor, 1e-4)  # capturable (eager) == plain
    assert rel(2) < max(3 * floor, 1e-4)  # capturable (replayed from a CUDA graph) == plain


@pytest.mark.skipif(not torch.cuda.is_available(), reason="gated-step contract uses fused Adam (CUDA)")
def test_gated_step_bitwise():
    torch.manual_seed(0)

    def mk_net():
        m = nn.Module()
        m.enc = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 32), nn.Tanh(), nn.Linear(32, 4))
        return m.to(dev)

    def snap(m, o):
        t = [p.detach().clone() for p in m.parameters()]
        for sub in (o.muon, o.adam):
            for st in sub.state.values():
                t += [v.detach().clone() for v in st.values() if torch.is_tensor(v)]
        return t

    def set_grads(m, seed):
        g = torch.Generator(device=dev).manual_seed(seed)
        for p in m.parameters():
            p.grad = torch.randn(p.shape, generator=g, device=dev)

    same = lambda xs, ys: all(torch.equal(x, y) for x, y in zip(xs, ys))  # noqa: E731
    for cap in (True, False):
        a = mk_net()
        b = copy.deepcopy(a)
        oa = MuonAdam(a, [a.enc], lr=1e-3, capturable=cap)
        ob = MuonAdam(b, [b.enc], lr=1e-3, capturable=cap)
        for i in range(3):
            set_grads(a, i), set_grads(b, i)
            oa.step(), ob.step(ok=torch.tensor(True, device=dev))
        assert same(snap(a, oa), snap(b, ob)), f"ok=True != plain (capturable={cap})"
        before = snap(b, ob)
        set_grads(b, 99)
        ob.step(ok=torch.tensor(False, device=dev))
        assert same(before, snap(b, ob)), f"ok=False changed state (capturable={cap})"

    # gated step replayed from a CUDA graph: ok=False frozen, ok=True moves
    m = mk_net()
    o = MuonAdam(m, [m.enc], lr=1e-3, capturable=True)
    okt = torch.ones((), dtype=torch.bool, device=dev)
    for i in range(3):
        set_grads(m, i), o.step(ok=okt)
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        for i in range(3):
            set_grads(m, 10 + i), o.step(ok=okt)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o.step(ok=okt)
    before = snap(m, o)
    okt.fill_(False), graph.replay(), torch.cuda.synchronize()
    frozen = same(before, snap(m, o))
    okt.fill_(True), graph.replay(), torch.cuda.synchronize()
    assert frozen and not same(before, snap(m, o)), "gated graph replay did not freeze on ok=False / move on ok=True"

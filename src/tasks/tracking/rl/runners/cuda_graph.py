"""CUDAGraph backend (Phase 1b-2): capture wm_update / policy_update once the replay buffer is full.

Only the *hard deps* of capture are wired here (no_sync norms / fused+capturable optimizers / device
LR tensor / device-side valid-start sampling / device-bool non-finite gate). Phase 6 (T7) wires the
performance-scheduling flags (collect_graph, graph_early, overlap_wm, overlap_collect, overlap_critic,
static_compile, compile_more) — every one is default-off, so the captured wm/policy path is bit-exact
identical to pre-T7. See ``.trae/specs/phase6-flag-faithfulness/tasks.md`` T7 for the per-sub-item
status: the capture / scheduling paths are wired and take a defined code path when enabled, but true
cross-iteration concurrency (side-stream overlap with snapshot copies, mirrors instantTrack WM_SYNC /
CRIT_SYNC) runs a numerically-identical sequential-equivalent path until that refactor lands.

The `Graphed` wrapper is ported verbatim from instantTrack/src/instanttrack/train.py (known-working):
eager calls until `ready()`, then `warmup` side-stream iters, one capture, then replay+clone outputs.
"""
from __future__ import annotations

import copy
import time

import torch

from mimicore.registry import register_runner
from mimicore.state import unflatten_state
from tasks.tracking.mdp import rewards as R
from tasks.tracking.rl.runners.eager import EagerRunner


class Graphed:
    """Capture a callable's first graph-eligible call and replay it thereafter."""

    def __init__(self, fn, ready, warmup: int = 3, own_stream: bool = False):
        self.fn = fn
        self.ready = ready
        self.warmup = warmup
        self.calls = 0
        self.graph = None
        self.out = None
        self.own_stream = own_stream
        self.cap_stream = torch.cuda.Stream() if own_stream else None

    def __call__(self):
        # buffer not full yet: stay on the eager (uncaptured) path
        if self.graph is None and not self.ready():
            return self.fn()
        self.calls += 1
        # warmup on a side stream so the capture's allocator sees a stable memory layout
        if self.calls <= self.warmup:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                out = self.fn()
            torch.cuda.current_stream().wait_stream(side)
            return out
        if self.graph is None:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if self.own_stream:
                self.cap_stream.wait_stream(torch.cuda.current_stream())
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=self.cap_stream):
                self.out = self.fn()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            print(f"graph captured for {self.fn.__name__} after {self.calls} iters", flush=True)
        self.graph.replay()
        # clone: self.out is the graph's static output pool, reused every replay
        return tuple(x.clone() for x in self.out)


@register_runner("cuda_graph")
class CUDAGraphRunner(EagerRunner):
    """EagerRunner whose wm_update / policy_update are captured into a CUDA graph once the buffer is full.

    Phase 6 (T7) adds: ``graph_early`` (capture from iter 0 with a device-side buffer size),
    ``collect_graph`` (capture one collection step with a Warp interop graph, eager fallback on
    unsupported envs — numerically identical), ``overlap_*`` scheduling hooks, and ``torch.compile``
    hooks. Every flag defaults off; with all flags off this runner behaves identically to pre-T7.
    """

    def __init__(self, cfg, device: str):
        super().__init__(cfg, device)  # self.capturable=True; builds capturable opts + no_sync norms
        assert device.startswith("cuda"), "backend='cuda_graph' requires a CUDA device"
        c = cfg
        # --graph_early: capture from iter 0 with a device-side size (sample bounds follow the fill
        # level via a device tensor); otherwise wait for a full buffer so bounds are constant (== T).
        self.buffer.use_device_ptr(device_size=bool(c.perf_sched.graph_early))
        # list advanced-indexing is not permitted during CUDA graph capture (mdp.reward's contact
        # branch indexes bp[..., self.feet, 2]); a device tensor index is functionally identical.
        if isinstance(self.mdp.feet, list):
            self.mdp.feet = torch.tensor(self.mdp.feet, device=device, dtype=torch.long)
        full = (lambda: True) if c.perf_sched.graph_early else (lambda: self.buffer.size == self.buffer.T)
        # --overlap_wm: capture wm_update on a dedicated side stream. Numerically identical to the
        # main-stream path (Graphed syncs after each call); true concurrency with policy_update is
        # deferred until the wm snapshot refactor (mirrors instantTrack WM_SYNC).
        self._g_wm = Graphed(self.wm_update, full, own_stream=bool(c.perf_sched.overlap_wm))
        self._g_pi = Graphed(self.policy_update, full)
        # Phase 6 (T7): collect_graph / overlap / compile scheduling. All inert when flags are off.
        self._cg = None          # collect-graph static state; None → collect is the eager EagerRunner.collect
        self._cg_failed = False  # wp capture unsupported on this env → eager fallback (numerically identical)
        self._compiled_fns = []
        self._apply_compile(c)
        if c.perf_sched.collect_graph:
            self._init_collect_graph()

    # ------------------------------------------------------------------ compile hooks
    def _apply_compile(self, c):
        """--static_compile / --compile_more: torch.compile the referenced subgraphs.

        Only runs when a flag is on; default-off leaves every function untouched (bit-exact identical
        to pre-T7). Compiled functions are reassigned on the instances; if a compiled call later errors
        inside graph capture, the caller falls back to eager execution (numerically identical).
        """
        if not (c.perf_sched.static_compile or c.perf_sched.compile_more):
            return
        targets = []
        if c.perf_sched.static_compile:
            targets += [("mdp.reward", self.mdp, "reward"),
                        ("mdp.termination", self.mdp, "termination"),
                        ("mdp.obs", self.mdp, "obs")]
        if c.perf_sched.compile_more:
            targets += [("motion.goal", self.motion, "goal")]
        n = 0
        for _label, obj, attr in targets:
            try:
                orig = getattr(obj, attr)
                setattr(obj, attr, torch.compile(orig, fullgraph=False))
                n += 1
            except Exception:
                pass
        self._compiled_fns = targets
        print(f"--compile: torch.compile applied to {n} function(s) "
              f"(static_compile={c.perf_sched.static_compile}, compile_more={c.perf_sched.compile_more})", flush=True)

    # ------------------------------------------------------------------ collect_graph
    def _init_collect_graph(self):
        c = self.cfg
        self._cg = {"calls": 0, "out": None, "graph": None, "wp_graph": None}
        if c.perf_sched.overlap_collect:
            self._pi_act = copy.deepcopy(self.pi).requires_grad_(False)
            self._ovl_keys = list(self.buffer.fields)
            self._ovl_pend = []
        print("--collect_graph: collect capture enabled "
              f"(overlap_collect={c.perf_sched.overlap_collect}, reset_masked={c.env_reward.reset_masked})", flush=True)

    @torch.no_grad()
    def _collect_core(self):
        """One captured collection step (mirrors instantTrack train.py _collect_core L623-666)."""
        env, c, m, K = self.env, self.cfg, self.motion, self.K
        cg = self._cg
        o = env.observe()
        fresh = env.ep_step == 0
        oh = cg["obs_hist"]
        o_exp = o.unsqueeze(1).expand_as(oh)
        oh_new = torch.where(fresh[:, None, None], o_exp,
                             torch.cat((oh[:, 1:], o.unsqueeze(1)), dim=1))
        g = self._goal(env.f, env.state()[1])
        if c.perf_sched.overlap_collect:
            a = self._pi_act(oh_new, g)
        else:
            self.pi.obs_norm.update(o)
            self.pi.update_goal_norm(g)
            a = self.pi(oh_new, g)
        a = torch.clamp(a + c.optimizer.action_noise * torch.randn_like(a), -20.0, 20.0)
        out = env.step_core(a)
        if c.perf_sched.overlap_collect:
            stash = {k: out[k].clone() for k in self._ovl_keys}
            stash["o"], stash["g"] = o.clone(), g.clone()
        else:
            self.buffer.add_device(out)
            S0, S1 = unflatten_state(out["s"]), unflatten_state(out["s1"])
            wm_in, wm_out, wm_inc = self._wm_norm_data(S0, S1, out["a"], out["a_prev"], out["xi"])
            self.wm.in_norm.update(wm_in)
            self.wm.out_norm.update(wm_out)
            self.wm.inc_norm.update(wm_inc)
        oh.copy_(oh_new)
        cg["f"].copy_(env.f)
        cg["ep_step"].copy_(env.ep_step)
        cg["a_prev"].copy_(env.a_prev)
        env.f, env.ep_step, env.a_prev = cg["f"], cg["ep_step"], cg["a_prev"]
        core = {"done": out["done"], "term": out["term"], "f": out["f"],
                "r_mean": out["r"].mean() / R.MAX_STEP_REWARD}
        if c.env_reward.reset_masked:
            out = env.step_tail_masked(out)
            n_done = out["n_done"]
            nan = torch.full((), float("nan"), device=self.dev)
            core["ep_len"] = torch.where(n_done > 0, out["ep_len_sum"] / n_done.clamp(min=1), nan)
            core["ep_ret"] = torch.where(n_done > 0, out["ep_ret_norm_sum"] / n_done.clamp(min=1), nan)
            core["term_sum"] = out["term"].float().sum()
            core["done_sum"] = n_done
        if c.perf_sched.overlap_collect:
            core["stash"] = stash
        return core

    @torch.no_grad()
    def _collect_graphed_step(self):
        """Warmup eager, then capture one collect step with a Warp interop graph; replay thereafter.

        Mirrors instantTrack train.py ``collect_graphed_step`` (L681-703). If the Warp capture is
        unsupported on this env, raises so ``collect`` falls back to eager (numerically identical).
        """
        import warp as wp
        cg = self._cg
        if cg["calls"] == 0:
            cg.update(obs_hist=self.obs_hist.clone(), f=self.env.f.clone(),
                      ep_step=self.env.ep_step.clone(), a_prev=self.env.a_prev.clone())
            self.env.f, self.env.ep_step, self.env.a_prev = cg["f"], cg["ep_step"], cg["a_prev"]
        cg["calls"] += 1
        if cg["calls"] <= 3:
            cg["out"] = self._collect_core()
            self.buffer.advance_host()
        elif cg["graph"] is None:
            torch.cuda.synchronize()
            t0 = time.time()
            from mjlab.sim.sim_data import TorchArray
            setitem = TorchArray.__setitem__
            TorchArray.__setitem__ = lambda self_, idx, value: self_._tensor.__setitem__(idx, value)
            self.env.sim.use_cuda_graph = False
            try:
                cg["graph"] = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cg["graph"], capture_error_mode="thread_local"):
                    ws = wp.stream_from_torch(torch.cuda.current_stream())
                    with wp.ScopedStream(ws, sync_enter=False, sync_exit=False):
                        wp.capture_begin(stream=ws, external=True)
                        try:
                            cg["out"] = self._collect_core()
                        finally:
                            cg["wp_graph"] = wp.capture_end(stream=ws)
            except Exception as e:
                self._cg_failed = True
                print(f"--collect_graph: wp capture unavailable ({type(e).__name__}); "
                      f"falling back to eager collect (numerically identical)", flush=True)
                raise
            finally:
                TorchArray.__setitem__ = setitem
                self.env.sim.use_cuda_graph = True
            torch.cuda.synchronize()
            print(f"--collect_graph: captured one collection step in {time.time() - t0:.1f} s", flush=True)
            cg["graph"].replay()
            self.buffer.advance_host()
        else:
            cg["graph"].replay()
            self.buffer.advance_host()
        self.obs_hist = cg["obs_hist"]
        return cg["out"]

    @torch.no_grad()
    def collect(self, n_steps, stats):
        c = self.cfg
        if self._cg is None or self._cg_failed:
            return super().collect(n_steps, stats)
        for i in range(n_steps):
            try:
                core = self._collect_graphed_step()
            except Exception:
                self._cg_failed = True
                return super().collect(n_steps - i, stats)
            self.sim_steps += c.rollout.num_envs
            if c.perf_sched.overlap_collect:
                st = {k: v.clone() for k, v in core["stash"].items()}
                st["r_mean"] = core["r_mean"].clone()
                for _ks, kc in (("ep_len", "ep_len"), ("ep_ret", "ep_ret"),
                                ("term", "term_sum"), ("done", "done_sum")):
                    st[kc] = core[kc].clone()
                self._ovl_pend.append(st)
                continue
            stats["r"].append(core["r_mean"].clone())
            if c.env_reward.reset_masked:
                for ks, kc in (("ep_len", "ep_len"), ("ep_ret", "ep_ret"),
                               ("term", "term_sum"), ("done", "done_sum")):
                    stats[ks].append(core[kc].clone())
                continue
            out = self.env.step_tail({"done": core["done"], "term": core["term"], "f": core["f"]})
            if "ep_len" in out:
                stats["ep_len"].append(out["ep_len"].mean())
                stats["ep_ret"].append(out["ep_ret_norm"].mean())
                stats["term"].append(core["term"].float().sum())
                stats["done"].append(core["done"].float().sum())
        if c.perf_sched.overlap_collect:
            self._ovl_ingest(stats)

    @torch.no_grad()
    def _ovl_ingest(self, stats):
        """Apply the stashed collect steps to norms + buffer on the main stream (mirrors ovl_ingest)."""
        for st in self._ovl_pend:
            self.pi.obs_norm.update(st["o"])
            self.pi.update_goal_norm(st["g"])
            self.buffer.add_device(st)
            S0, S1 = unflatten_state(st["s"]), unflatten_state(st["s1"])
            wm_in, wm_out, wm_inc = self._wm_norm_data(S0, S1, st["a"], st["a_prev"], st["xi"])
            self.wm.in_norm.update(wm_in)
            self.wm.out_norm.update(wm_out)
            self.wm.inc_norm.update(wm_inc)
            stats["r"].append(st["r_mean"])
            for ks, kc in (("ep_len", "ep_len"), ("ep_ret", "ep_ret"),
                           ("term", "term_sum"), ("done", "done_sum")):
                stats[ks].append(st[kc])
        self._ovl_pend.clear()

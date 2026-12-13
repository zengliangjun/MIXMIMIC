"""Eprobe subsystem (Phase 6 T6): evaluation-guided reset steering.

Extracted from :class:`mimic.rl.runners.eager.EagerRunner` as a mixin so
the ~110 lines of eprobe logic live in one focused module. Faithful port of
instantTrack ``train.py`` L808-1012: an evaluation-mode sweep of the EMA policy
over all clips marks first-failure frames; the per-bin failure counts are spread
over ``eprobe_win`` bins before each failure and fed to ``env.set_focus`` so a
share of training resets target pre-failure windows. Inert when
``eprobe_share == 0`` (default): no probe sim, no sweep, no focus.

Design note (state stays on the runner): the eprobe state attributes
(``ep_tile`` / ``ep_fail`` / ``ep_next`` / ``penv`` / ...) are written onto
``self`` by ``_eprobe_setup`` and read/mutated in place. They must remain runner
attributes — not nested under a sub-object — because ``checkpoint.py`` reads
``runner.ep_fail`` / ``runner.ep_enabled`` by name and ``tests/test_eprobe.py``
mutates ``r.ep_fail`` / ``r.ep_tile_score`` directly. The mixin only moves the
*methods*; the attribute surface on ``EagerRunner`` is unchanged, so the
dual-state contract and checkpoint round-trip are preserved.
"""

from __future__ import annotations

import time

import torch


class EprobeMixin:
    """Eprobe methods mixed into :class:`EagerRunner`; state lives on ``self``."""

    # ============================================================ eprobe (Phase 6 T6)
    # Faithful port of instantTrack train.py L808-1012: an evaluation-mode sweep of
    # the EMA policy over all clips marks first-failure frames; the per-bin failure
    # counts are spread over ``eprobe_win`` bins before each failure and fed to
    # ``env.set_focus`` so a share of training resets target pre-failure windows.
    # Inert when ``eprobe_share == 0`` (default): no probe sim, no sweep, no focus.
    @torch.no_grad()
    def _eprobe_setup(self) -> None:
        c, m, dev = self.cfg, self.motion, self.dev
        assert self.pi_avg is not None, "eprobe_share > 0 requires pi_ema > 0 (sweep rolls out the EMA policy)"
        # one tile every eprobe_tile frames within each clip (excluding the last frame)
        ep_tile = torch.cat([torch.arange(int(m.clip_start[ci]), int(m.clip_end[ci]) - 1, c.eprobe.eprobe_tile)
                             for ci in range(len(m.names))]).to(dev)
        self.ep_tile = ep_tile
        self.ep_n_tile = int(ep_tile.numel())
        self.ep_p = min(c.eprobe.eprobe_active, self.ep_n_tile) if c.eprobe.eprobe_active > 0 else self.ep_n_tile
        self.ep_tile_score = torch.zeros(self.ep_n_tile, device=dev)               # decayed failures per tile
        self.ep_tile_age = (torch.full((self.ep_n_tile,), 1 << 20, dtype=torch.long, device=dev)
                            + torch.randperm(self.ep_n_tile, device=dev))         # sweeps since last probed
        self.ep_sel = [torch.arange(self.ep_p, device=dev)]
        self.ep_fail = torch.zeros(m.num_bins, device=dev)                          # decayed first-failure counts / bin
        # bin b -> next bin of the same clip (or itself at the clip end); walking it
        # eprobe_win times spreads a failure weight back over the window before it.
        nxt = torch.arange(m.num_bins, device=dev) + 1
        self.ep_next = torch.where((nxt < m.num_bins) & (m.bin_clip[nxt.clamp(max=m.num_bins - 1)] == m.bin_clip),
                                   nxt, nxt - 1)
        # probe simulator: eval-mode, no DR, no reset noise (clean deployed-policy rollouts)
        # Built through the task-provided env_factory (RuntimeBundle.env_factory) so the
        # generic mixin never imports a concrete simulator. Tracking forwards the exact
        # kwargs the probe call used pre-refactor → byte-identical construction.
        self.penv = self.make_env(self.ep_p, eval_mode=True, randomize=False, reset_noise=False,
                                  reset_sampling=c.env_reward.reset_sampling,
                                  uniform_over=c.env_reward.uniform_over)
        if c.eprobe.eprobe_graph or c.eprobe.eprobe_async:
            # T6 implements the numerically-identical eager sweep; graph/async capture
            # (perf only) is wired in T7 alongside collect_graph.
            print("--eprobe: eprobe_graph/eprobe_async requested; using eager sweep (numerically identical)",
                  flush=True)
        print(f"--eprobe: {self.ep_p} probe worlds of {self.ep_n_tile} tiles of {c.eprobe.eprobe_tile} frames",
              flush=True)

    def _eprobe_select(self) -> torch.Tensor:
        """Tile index of each probe world for the next sweep (instantTrack L832-841)."""
        if self.ep_p == self.ep_n_tile:
            return torch.arange(self.ep_n_tile, device=self.dev)
        nf = min(int((self.ep_tile_score > 0).sum()), self.ep_p // 2)
        hot = torch.argsort(self.ep_tile_score, descending=True)[:nf]
        age = self.ep_tile_age.clone()
        age[hot] = -1
        rest = torch.argsort(age, descending=True)[: self.ep_p - nf]
        return torch.cat((hot, rest))

    @torch.no_grad()
    def _eprobe_sweep_eager(self, n_steps: int, stop: torch.Tensor, fcap: torch.Tensor) -> torch.Tensor:
        """Roll out the EMA policy on the probe sim; return each probe's first-failure
        frame (-1 if it survived) — instantTrack L844-860."""
        penv, m, K, Hh = self.penv, self.motion, self.K, self.Hh
        pi = self.pi_avg.module
        hist = None
        fail_f = torch.full((self.ep_p,), -1, dtype=torch.long, device=self.dev)
        for _ in range(n_steps):
            o = penv.observe()
            hist = (o.unsqueeze(1).repeat(1, Hh, 1) if hist is None
                    else torch.cat((hist[:, 1:], o.unsqueeze(1)), 1))
            a = pi(hist, self._goal(penv.f, penv.state()[1]))
            alive = ~penv.done_eval.clone()
            f_now = penv.f.clone()
            out = penv.step(a)
            bad = out["term"] | ~torch.isfinite(a).all(-1)
            fail_f = torch.where(alive & bad, f_now, fail_f)   # a non-finite action counts as failed
            penv.done_eval |= penv.f >= stop
            penv.f = torch.minimum(penv.f, fcap)
            if bool(penv.done_eval.all()):
                break
        return fail_f

    @torch.no_grad()
    def _eprobe_burst(self, it: int) -> None:
        """One sweep over the selected tiles; updates failure stats + reset focus — L937-965."""
        c, m, dev = self.cfg, self.motion, self.dev
        t0 = time.time()
        self.ep_sel[0] = self._eprobe_select()
        tiles = self.ep_tile[self.ep_sel[0]]
        cid = m.clip_id[tiles]
        lead = int(torch.randint(c.eprobe.eprobe_lead_min, c.eprobe.eprobe_lead_max + 1, (1,)))
        f0 = torch.maximum(tiles - lead, m.clip_start[cid])
        stop = torch.minimum(tiles + c.eprobe.eprobe_tile, m.clip_end[cid])
        fcap = torch.minimum(stop, m.clip_end[cid] - 1)
        penv = self.penv
        penv.done_eval[:] = False
        penv.failed_eval[:] = False
        penv.reset(torch.arange(self.ep_p, device=dev), f0)
        fail_f = self._eprobe_sweep_eager(lead + c.eprobe.eprobe_tile, stop, fcap)
        self._eprobe_finish(it, lead, t0, fail_f)

    @torch.no_grad()
    def _eprobe_finish(self, it: int, lead: int, t0: float, fail_f: torch.Tensor) -> None:
        """Update tile/bin failure stats and steer the reset focus — instantTrack L994-1012."""
        c, m, dev, P = self.cfg, self.motion, self.dev, self.ep_p
        self.ep_tile_score.mul_(c.eprobe.eprobe_decay)
        self.ep_tile_score.index_add_(0, self.ep_sel[0], (fail_f >= 0).float())
        self.ep_tile_age.add_(1)
        self.ep_tile_age[self.ep_sel[0]] = 0
        self.ep_fail.mul_(c.eprobe.eprobe_decay)
        fb = m.frame_bin[fail_f[fail_f >= 0].clamp(max=m.num_frames - 1)]
        self.ep_fail.index_add_(0, fb, torch.ones_like(fb, dtype=self.ep_fail.dtype))
        if float(self.ep_fail.sum()) > 0:
            w, q = self.ep_fail.clone(), self.ep_fail.clone()
            nb = torch.arange(m.num_bins, device=dev)
            for _ in range(c.eprobe.eprobe_win):  # q[b] = sum of w over b .. b+win (same clip)
                w = w[self.ep_next] * (self.ep_next != nb).float()
                q += w
            self.env.set_focus(q / q.sum(), c.eprobe.eprobe_share)
        nf = int((fail_f >= 0).sum())
        print(f"--eprobe it {it}: lead {lead} | {nf}/{P} failures | {time.time() - t0:.1f} s", flush=True)

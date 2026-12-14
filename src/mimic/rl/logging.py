"""TensorBoard + console training logger (modeled on supermimic ``base/utils/logger.py``).

One call to :meth:`TrainLogger.log` writes one TensorBoard step and one console
block. Scalars are grouped by prefix:

* ``Loss/*``  world-model / policy / value / imagined-reward losses
* ``Algo/*``  LR, policy multiplier, action statistics
* ``Train/*`` real-env return, episode length, termination fraction
* ``Perf/*``  wall-clock timings, fps, ETA
* ``Episode_Reward/*`` / ``Episode_Termination/*`` / ``Episode_Metrics/*`` /
  ``Curriculum/*`` / ``Metrics/*`` — mjlab's own namespaced ``extras["log"]``
  keys, forwarded verbatim by the task runtime.

The writer is created lazily so a run without ``run_dir`` / ``log_dir`` (the
test default) never creates an empty ``runs/`` tree; tensorboard is an optional
import and its absence only disables the event files, not training.
"""

from __future__ import annotations

import os
import time

try:  # tensorboard ships with mjlab/rsl-rl in the locked env, but stay optional
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - exercised only on minimal installs
    SummaryWriter = None

WIDTH = 80
PAD = 40


class TrainLogger:
    """Console + TensorBoard scalar logger with hierarchical tag names."""

    def __init__(self, run_name: str | None = None, run_dir: str | None = None,
                 log_dir: str | None = None, total_it: int | None = None):
        self.run_name = run_name
        self.total_it = total_it
        # Explicit --log_dir wins; otherwise nest under the run dir so a single
        # `tensorboard --logdir runs/` sees every run as a sub-run.
        self._tb_dir = log_dir or (os.path.join(run_dir, "tensorboard") if run_dir else None)
        self.writer = None
        self._start = time.time()

    # ------------------------------------------------------------------ writer
    def _ensure_writer(self):
        if self.writer is None and self._tb_dir and SummaryWriter is not None:
            os.makedirs(self._tb_dir, exist_ok=True)
            self.writer = SummaryWriter(log_dir=self._tb_dir)
        return self.writer

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------------- log
    def log(self, it: int, *, algo: dict[str, float], train: dict[str, float],
            env: dict[str, float] | None = None, perf: dict[str, float] | None = None) -> None:
        """Write one TB step and one console block at iteration ``it``."""
        env = env or {}
        perf = perf or {}
        elapsed = perf.get("elapsed_s", time.time() - self._start)
        total_it = self.total_it or it

        writer = self._ensure_writer()
        if writer is not None:
            row = {**algo, **train, **env}
            row.update({f"Perf/{k}": v for k, v in perf.items() if k != "elapsed_s"})
            for key, value in row.items():
                if value is None:
                    continue
                writer.add_scalar(key, float(value), it)

        lines = ["#" * WIDTH, f" Learning iteration {it}/{total_it} ".center(WIDTH), ""]
        if self.run_name:
            lines.append(f"{'Run name:':>{PAD}} {self.run_name}")
        if "sim_steps" in perf:
            lines.append(f"{'Total steps:':>{PAD}} {int(perf['sim_steps'])}")
        if "fps" in perf:
            lines.append(f"{'Steps per second:':>{PAD}} {perf['fps']:.0f}")
        for key, label in (("collection_s", "Collection time:"),
                           ("wm_s", "WM learning time:"),
                           ("policy_s", "Policy learning time:")):
            if key in perf:
                lines.append(f"{label:>{PAD}} {perf[key]:.3f}s")
        for key, value in algo.items():
            lines.append(f"{key + ':':>{PAD}} {value:.4f}")
        for key, value in train.items():
            lines.append(f"{key + ':':>{PAD}} {value:.4f}")
        for key, value in env.items():
            lines.append(f"{key + ':':>{PAD}} {value:.4f}")
        lines.append("-" * WIDTH)
        if "iteration_s" in perf:
            lines.append(f"{'Iteration time:':>{PAD}} {perf['iteration_s']:.2f}s")
        lines.append(f"{'Time elapsed:':>{PAD}} {time.strftime('%H:%M:%S', time.gmtime(elapsed))}")
        if "eta_s" in perf:
            lines.append(f"{'ETA:':>{PAD}} {time.strftime('%H:%M:%S', time.gmtime(perf['eta_s']))}")
        lines.append("#" * WIDTH)
        print("\n".join(lines), flush=True)

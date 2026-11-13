"""``direct_bptt`` gradient: the runner's existing policy-update, extracted.

Registered as ``"direct_bptt"``. ``DirectBPTT.process`` reproduces
``EagerRunner.policy_update``'s gradient block verbatim (``-J.mean().backward()``
-> global-norm clip -> ``pi_clip_value`` -> finite gate -> optimizer step), so
the default path is bit-identical to the pre-Phase-3 hardcoded behavior (AC-7
regression guard, spec F3.1). The runner's ``policy_update`` still owns the
imagined rollout + critic fit; only the policy-gradient step is delegated here.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from mimicore.registry import register_gradient


def direct_bptt_step(runner, J: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Policy gradient step verbatim from ``runner.policy_update`` L279-302.

    Returns ``(loss.detach(), grad_norm.detach())`` for the caller's logging.
    """
    cfg = runner.cfg
    loss = -J.mean()
    runner.opt_pi.zero_grad(set_to_none=True)
    loss.backward()
    gn = nn.utils.clip_grad_norm_(runner.pi.parameters(), 1.0)
    if cfg.systems.pi_clip_value > 0:
        nn.utils.clip_grad_value_(runner.pi.parameters(), cfg.systems.pi_clip_value)
    if runner.capturable:
        finite = torch.isfinite(gn)
        runner.nonfinite.add_((~finite).long())
        for p in runner.pi.parameters():
            if p.grad is not None:
                p.grad.copy_(torch.where(finite, p.grad, 0.0))
        if isinstance(runner.opt_pi, torch.optim.Optimizer):
            runner.opt_pi.found_inf = (~finite).float()
            try:
                runner.opt_pi.step()
            finally:
                runner.opt_pi.found_inf = None
        else:
            runner.opt_pi.step(ok=finite)
    elif torch.isfinite(gn):
        runner.opt_pi.step()
    return loss.detach(), gn.detach()


@register_gradient("direct_bptt")
class DirectBPTT:
    """Default policy-gradient recipe (SuperMimic / instantTrack / shac)."""

    def __init__(self, cfg):
        self.cfg = cfg

    def process(self, runner, data) -> tuple[torch.Tensor, torch.Tensor]:
        return direct_bptt_step(runner, data["J"])

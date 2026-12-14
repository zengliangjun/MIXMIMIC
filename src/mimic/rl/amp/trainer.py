"""Discriminator training + style-reward blending for AMP.

One update scores imagined transitions (from the replayed simulator states)
against expert pairs, adds the gradient penalty, and folds the raw features
into the running statistics. Mirrors ``supermimic.amp.trainer`` with the
discriminator and normalizer vendored into :mod:`mimic.rl.amp`.

``blend_reward`` is the other half: it replaces the imagined task reward with
``(1 - lerp) * style + lerp * task`` on the policy-learner rollout. Only the
task term is differentiable through the world model; the style term is a
per-step constant (the reference's ``AmpRewardFn``).
"""

from __future__ import annotations

import torch

from mimic.rl.amp.discriminator import Discriminator
from mimic.rl.amp.experts import ExpertPairs
from mimic.rl.amp.features import AmpFeatureExtractor
from mimic.rl.amp.normalizer import FeatureNormalizer
from mimicore.state import unflatten_state


class AmpTrainer:
    """Owns the discriminator, its optimizer and the feature normalizer.

    ``cfg`` is the algorithm preset's :class:`mimic.config_components.AmpCfg`,
    so every knob is serialized with the checkpoint's ``args`` and CLI-overridable.
    """

    def __init__(self, cfg, features: AmpFeatureExtractor, experts: ExpertPairs,
                 device: str) -> None:
        self.cfg = cfg
        self.features = features
        self.experts = experts
        self.device = device
        self.lerp = float(cfg.amp_task_lerp)
        self.discriminator = Discriminator(
            input_dim=features.dim * 2,
            amp_reward_coef=cfg.amp_reward_coef,
            hidden_layer_sizes=tuple(cfg.amp_disc_hidden),
            task_reward_lerp=cfg.amp_task_lerp,
        ).to(device)
        self.normalizer = FeatureNormalizer(features.dim, device=device)
        self.optimizer = torch.optim.Adam(
            [
                {"params": self.discriminator.trunk.parameters(),
                 "weight_decay": cfg.amp_trunk_wd},
                {"params": self.discriminator.amp_linear.parameters(),
                 "weight_decay": cfg.amp_head_wd},
            ],
            lr=cfg.amp_lr,
        )
        self.updates = 0

    # ------------------------------------------------------------------ reward
    def blend_reward(self, task_reward: torch.Tensor, S0, Ss) -> torch.Tensor:
        """``(1 - lerp) * style + lerp * task`` for one imagined rollout.

        ``task_reward`` is the flat ``(H * B,)`` reward of the policy learner;
        ``S0`` is the start state (leading ``B``) and ``Ss`` the ``H`` predicted
        post-step states, so the pairs are exactly ``(S0, S1), (S1, S2), …``.
        Only the style term is no-grad; the task term keeps its world-model graph.
        """
        with torch.no_grad():
            prev = self.features.from_state(S0)
            styles = []
            for S in Ss:
                cur = self.features.from_state(S)
                style, _ = self.discriminator.predict_style_reward(prev, cur, self.normalizer)
                styles.append(style)
                prev = cur
            style = torch.cat(styles, 0)
        return self.lerp * task_reward + (1.0 - self.lerp) * style

    # ------------------------------------------------------------------ update
    def update(self, replay_buffer) -> dict[str, float]:
        """One discriminator step from replayed 2-frame windows; returns metrics."""
        batch = int(self.cfg.amp_batch)
        window = replay_buffer.sample_windows(batch, 2)
        states = window["s"]  # (B, 2, state_dim): pre-state of consecutive transitions
        valid = window["mask"][:, 1] > 0
        if bool(valid.any()):
            states = states[valid]
        S0 = unflatten_state(states[:, 0])
        S1 = unflatten_state(states[:, 1])

        with torch.no_grad():
            real = self.features.from_state(S0)
            next_real = self.features.from_state(S1)
            expert, next_expert = self.experts.sample(real.shape[0])
            normalizer = self.normalizer
            state, next_state, expert_state, expert_next = (
                normalizer.normalize_torch(tensor, self.device)
                for tensor in (real, next_real, expert, next_expert)
            )

        discriminator = self.discriminator
        discriminator.train()
        policy_score = discriminator(torch.cat((state, next_state), dim=-1))
        expert_score = discriminator(torch.cat((expert_state, expert_next), dim=-1))
        classification = 0.5 * (
            (expert_score - 1).square().mean() + (policy_score + 1).square().mean()
        )
        # The reference applies the penalty to raw (un-normalized) expert features.
        penalty = discriminator.compute_grad_pen(
            expert.detach(), next_expert.detach(), lambda_=self.cfg.amp_grad_penalty
        )

        self.optimizer.zero_grad(set_to_none=True)
        (classification + penalty).backward()
        torch.nn.utils.clip_grad_norm_(discriminator.parameters(), self.cfg.amp_grad_clip)
        self.optimizer.step()
        self.optimizer.zero_grad(set_to_none=True)

        for features in (real, next_real, expert, next_expert):
            self.normalizer.update(features)
        self.updates += 1

        return {
            "Amp/discriminator_loss": float(classification.detach()),
            "Amp/gradient_penalty": float(penalty.detach()),
            "Amp/policy_score": float(policy_score.mean().detach()),
            "Amp/expert_score": float(expert_score.mean().detach()),
        }

    # -------------------------------------------------------------- checkpoint
    def state_dict(self) -> dict[str, object]:
        """Everything needed to resume: network, statistics, optimizer, step count."""
        return {
            "discriminator": self.discriminator.state_dict(),
            "normalizer": self.normalizer.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "updates": self.updates,
        }

    def load_state_dict(self, state: dict[str, object]) -> None:
        """Restore a checkpoint written by :meth:`state_dict`."""
        self.discriminator.load_state_dict(state["discriminator"])
        self.normalizer.load_state_dict(state["normalizer"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = int(state["updates"])

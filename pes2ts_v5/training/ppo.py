"""PPO update plan (V7.0): 4 epochs of minibatch steps, no optimizer, no backward.

``PPOUpdatePlan`` is an *iterator of* :class:`PPOStep`.  Each step carries the
loss tensor evaluated under the **current** model (so the trainer may step
the optimizer between steps), the frozen-signature
:func:`pes2ts_v5.losses.rp_rl.ppo_loss` breakdown and the minibatch indices.
Statistics (approx_kl / clip_frac / value_loss) are recorded once the trainer
asks for the next step; an ``approx_kl`` above ``config.max_kl`` stops the
plan early.  The batch is marked consumed when the plan finishes, stops or
is closed, so it can never be reused.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Iterator

import torch

from pes2ts_v5.data.rp_batch import RPBatchError, RPOnPolicyBatch
from pes2ts_v5.losses.rp_rl import RPLossBreakdown, ppo_loss
from pes2ts_v5.models.rp_rl.model import RPActorCritic


@dataclass(frozen=True, slots=True)
class PPOStep:
    """One minibatch evaluation under the current policy (trainer does backward/step)."""

    epoch: int
    loss: torch.Tensor
    breakdown: RPLossBreakdown
    indices: torch.Tensor
    minibatch_id: str


class PPOUpdatePlan:
    """Iterate ``for step in plan: backward_step(step.loss)``."""

    def __init__(self, model: RPActorCritic, batch: RPOnPolicyBatch, config, *,
                 device: str = "cpu") -> None:
        batch.assert_fresh(model.policy_version)
        self.model, self.batch, self.config, self.device = model, batch, config, device
        self.anchor_log_prob = batch.anchor_log_prob.clone().detach()
        self.history: list[dict[str, Any]] = []
        self.stopped_early = False
        self.completed = False
        self._pending: PPOStep | None = None

    def __len__(self) -> int:
        n = self.batch.n_valid
        mbs = max(1, int(self.config.minibatch_size))
        return int(self.config.epochs) * ((n + mbs - 1) // mbs)

    # -- one minibatch ------------------------------------------------------------
    def _evaluate(self, sub: RPOnPolicyBatch) -> tuple[Any, torch.Tensor]:
        logps, means, entropies, values = [], [], [], []
        width = sub.actions.shape[2]
        for (view,), action, (cview,) in zip(sub.views, sub.actions[:, 0], sub.critic_views, strict=True):
            # batches are padded to the widest molecule; the policy lives on the view's atoms
            n_atoms = int(view.active_mask.shape[0])
            out = self.model.evaluate(view, action[:n_atoms])
            padded = torch.zeros((width, 3), dtype=torch.float32)
            padded[: out.mean.shape[0]] = out.mean
            logps.append(out.log_prob)
            means.append(padded)
            entropies.append(out.entropy)
            values.append(self.model.value(cview))
        stacked_means = torch.stack(means).unsqueeze(1)
        policy = SimpleNamespace(log_prob=torch.stack(logps).unsqueeze(1), mean=stacked_means,
                                 entropy=torch.stack(entropies).unsqueeze(1))
        return policy, torch.stack(values).unsqueeze(1)

    def __iter__(self) -> Iterator[PPOStep]:
        try:
            for epoch in range(int(self.config.epochs)):
                for idx in self.batch.minibatch_order(epoch, int(self.config.minibatch_size)):
                    if self.stopped_early:
                        return
                    if self._pending is not None:
                        pending, self._pending = self._pending, None
                        self._record(pending)
                        if pending.breakdown.approx_kl > float(self.config.max_kl):
                            self.stopped_early = True
                            return
                    self.model.assert_frozen_gradients_clean()
                    sub = self.batch.minibatch(idx, device=self.device)
                    policy, values = self._evaluate(sub)
                    breakdown = ppo_loss(sub, new_policy=policy, values=values, config=self.config)
                    self._pending = PPOStep(epoch, breakdown.loss, breakdown, idx, sub.batch_id)
                    yield self._pending
            if self._pending is not None:
                self._record(self._pending)
                self.completed = True
        finally:
            self.batch.mark_consumed()

    def _record(self, step: PPOStep) -> None:
        self.history.append({"epoch": step.epoch, "minibatch_id": step.minibatch_id,
                             "indices": step.indices.tolist(), **step.breakdown.stats()})
        self._pending = None

    # -- reporting ----------------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        hist = self.history

        def mean(key: str) -> float:
            return (sum(h[key] for h in hist) / len(hist)) if hist else 0.0

        # Per-step ratio spread over the last epoch (meaningful even when every
        # minibatch holds a single sample) and the critic's explained variance
        # on the collected batch (collection-time values vs. GAE returns).
        last_epoch = hist[-1]["epoch"] if hist else -1
        ratios = torch.tensor([h["ratio_mean"] for h in hist if h["epoch"] == last_epoch], dtype=torch.float64)
        ratio_std = float(ratios.std(unbiased=False)) if ratios.numel() > 1 else 0.0
        ret, val = self.batch.returns[self.batch.mask], self.batch.old_values[self.batch.mask]
        var_ret = float(ret.var(unbiased=False)) if ret.numel() > 1 else 0.0
        explained_variance = (1.0 - float((ret - val).var(unbiased=False)) / var_ret) if var_ret > 1e-12 else 0.0
        return {"epochs": int(self.config.epochs), "n_steps": len(hist), "completed": self.completed,
                "stopped_early": self.stopped_early, "batch_id": self.batch.batch_id,
                "batch_consumed": self.batch.consumed, "n_valid": self.batch.n_valid,
                "mean_approx_kl": mean("approx_kl"), "max_approx_kl": max(
                    (h["approx_kl"] for h in hist), default=0.0),
                "mean_clip_frac": mean("clip_frac"), "mean_value_loss": mean("value_loss"),
                "mean_policy_loss": mean("policy_loss"), "ratio_std": ratio_std,
                "explained_variance": explained_variance,
                "advantage_std_raw": self.batch.advantage_statistics()[1], "history": hist}

    def assert_consumed(self) -> None:
        if not self.batch.consumed:
            raise RPBatchError("BATCH_NOT_CONSUMED", f"{self.batch.batch_id} was not marked consumed")


__all__ = ["PPOStep", "PPOUpdatePlan"]

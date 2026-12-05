"""``RPOnPolicyBatch``: padded [B,T,N,3] on-policy PPO batch with reuse guards.

The batch is bound to its ``collection_policy_version``; ``old_log_prob`` /
``old_values`` / ``advantages`` are detached at collection time and the
anchor log-probabilities for ``KL(anchor || current)`` are stored once.
``assert_fresh`` rejects a consumed batch or a version mismatch, so a batch
can never enter two PPO iterations.  Only ``role="ppo"`` episodes are
accepted (flow / DAgger samples carry ``role="flow"`` and are refused).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Final

import numpy as np
import torch

from pes2ts_core.contracts.core import TypedContractError
from pes2ts_v5.data.rp_rollout import RPEpisode
from pes2ts_v5.data.rp_views import RPActorView, RPCriticView
from pes2ts_v5.training.gae import compute_gae

BATCH_SCHEMA: Final[str] = "pes2ts_rp_on_policy_batch_v1"


class RPBatchError(TypedContractError, RuntimeError):
    """Typed refusal of an illegal batch construction / reuse."""


@dataclass
class RPOnPolicyBatch:
    """Padded batch; ``mask[b,t]`` marks real transitions."""

    batch_id: str
    collection_policy_version: str
    actions: torch.Tensor              # [B,T,N,3]
    old_mean: torch.Tensor             # [B,T,N,3]
    std: float
    old_log_prob: torch.Tensor         # [B,T]
    anchor_log_prob: torch.Tensor      # [B,T]
    old_values: torch.Tensor           # [B,T]
    rewards: torch.Tensor              # [B,T]
    advantages: torch.Tensor           # [B,T]
    returns: torch.Tensor              # [B,T]
    mask: torch.Tensor                 # [B,T] bool
    component_mask: torch.Tensor       # [B,N,3] bool
    terminated: torch.Tensor           # [B,T]
    truncated: torch.Tensor            # [B,T]
    bootstrap_values: torch.Tensor     # [B]
    flow_targets: torch.Tensor         # [B,T,N,3]
    flow_mask: torch.Tensor            # [B,T]
    episode_ids: list[str]
    views: list[list[RPActorView | None]] = field(default_factory=list)
    critic_views: list[list[RPCriticView | None]] = field(default_factory=list)
    role: str = "ppo"
    consumed: bool = False
    order_seed: int = 0
    meta: dict[str, Any] = field(default_factory=dict)
    #: Advantage moments over the WHOLE rollout batch, set once by ``build_batch``
    #: and inherited by every minibatch (see ``advantage_statistics``).
    advantage_mean: float | None = None
    advantage_std: float | None = None
    #: BC anchor targets (initial-actor mean per step, ``[B,T,N,3]``) and their mask.
    anchor_targets: torch.Tensor | None = None
    anchor_mask: torch.Tensor | None = None

    # -- guards ----------------------------------------------------------------
    @property
    def n_valid(self) -> int:
        return int(self.mask.sum())

    def advantage_statistics(self) -> tuple[float, float]:
        """``(mean, std)`` used to normalise advantages: batch-wide when known.

        Normalising per minibatch zeroes the signal for small minibatches (a
        single-sample minibatch has a zero centred advantage -- the V7.0 P0
        "actor zero-update" root cause, 2026-12-05).  A hand-built batch without
        stored moments falls back to its own valid advantages.
        """
        if self.advantage_mean is None or self.advantage_std is None:
            valid = self.advantages[self.mask]
            if valid.numel() == 0:
                return 0.0, 0.0
            return float(valid.mean()), float(valid.var(unbiased=False).sqrt())
        return float(self.advantage_mean), float(self.advantage_std)

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.mask.shape) + (self.actions.shape[2],)  # type: ignore[return-value]

    def mark_consumed(self) -> None:
        self.consumed = True

    def assert_fresh(self, current_version: str) -> None:
        if self.consumed:
            raise RPBatchError("BATCH_CONSUMED", f"{self.batch_id} was already consumed by a PPO update")
        if current_version != self.collection_policy_version:
            raise RPBatchError("POLICY_VERSION_MISMATCH",
                               f"batch collected under {self.collection_policy_version[:12]} "
                               f"but policy is {current_version[:12]}")

    # -- minibatches -------------------------------------------------------------
    def minibatch_order(self, epoch: int, minibatch_size: int) -> list[torch.Tensor]:
        """Flat indices of valid (b,t) pairs, fixed-seed permutation per epoch."""
        if minibatch_size < 1:
            raise RPBatchError("MINIBATCH_SIZE", "minibatch_size must be >= 1")
        g = torch.Generator().manual_seed(int(self.order_seed) * 1000 + int(epoch))
        perm = torch.randperm(self.n_valid, generator=g)
        return [perm[i:i + minibatch_size] for i in range(0, self.n_valid, minibatch_size)]

    def flat_index(self) -> torch.Tensor:
        """``[n_valid, 2]`` (b, t) coordinates of the valid transitions in row-major order."""
        return self.mask.nonzero(as_tuple=False)

    def minibatch(self, idx: torch.Tensor, *, device: str = "cpu") -> "RPOnPolicyBatch":
        """Sub-batch of the flat indices ``idx`` laid out as ``[M,1]``."""
        coord = self.flat_index()[idx]
        b, t = coord[:, 0], coord[:, 1]
        rows = (b, t)

        def pick(x: torch.Tensor) -> torch.Tensor:
            return (x[b] if x.ndim == 1 else x[rows]).to(device)
        sub = RPOnPolicyBatch(
            batch_id=f"{self.batch_id}#{','.join(map(str, idx.tolist()))}",
            collection_policy_version=self.collection_policy_version,
            actions=pick(self.actions).unsqueeze(1), old_mean=pick(self.old_mean).unsqueeze(1),
            std=self.std, old_log_prob=pick(self.old_log_prob).unsqueeze(1),
            anchor_log_prob=pick(self.anchor_log_prob).unsqueeze(1),
            old_values=pick(self.old_values).unsqueeze(1), rewards=pick(self.rewards).unsqueeze(1),
            advantages=pick(self.advantages).unsqueeze(1), returns=pick(self.returns).unsqueeze(1),
            mask=torch.ones((idx.numel(), 1), dtype=torch.bool, device=device),
            component_mask=self.component_mask[b].to(device),
            terminated=pick(self.terminated).unsqueeze(1), truncated=pick(self.truncated).unsqueeze(1),
            bootstrap_values=pick(self.bootstrap_values),
            flow_targets=pick(self.flow_targets).unsqueeze(1), flow_mask=pick(self.flow_mask).unsqueeze(1),
            anchor_targets=None if self.anchor_targets is None else pick(self.anchor_targets).unsqueeze(1),
            anchor_mask=None if self.anchor_mask is None else pick(self.anchor_mask).unsqueeze(1),
            episode_ids=[self.episode_ids[int(i)] for i in b.tolist()],
            views=[[self.views[int(bi)][int(ti)]] for bi, ti in coord.tolist()],
            critic_views=[[self.critic_views[int(bi)][int(ti)]] for bi, ti in coord.tolist()],
            role=self.role, order_seed=self.order_seed, meta=dict(self.meta),
            advantage_mean=self.advantage_mean, advantage_std=self.advantage_std)
        return sub

    def describe(self) -> dict[str, Any]:
        return {"schema": BATCH_SCHEMA, "batch_id": self.batch_id, "shape": list(self.shape),
                "n_valid": self.n_valid, "consumed": self.consumed, "role": self.role,
                "collection_policy_version": self.collection_policy_version}


def build_batch(episodes: list[RPEpisode], *, config, batch_id: str, order_seed: int = 0) -> RPOnPolicyBatch:
    """Pad episodes, compute GAE and detach the collection-time quantities."""
    if not episodes:
        raise RPBatchError("BATCH_EMPTY", "no episodes")
    roles = {ep.role for ep in episodes}
    if roles != {"ppo"}:
        raise RPBatchError("ROLE_REJECTED", f"only role='ppo' episodes enter PPO, got {sorted(roles)}")
    versions = {ep.policy_version for ep in episodes}
    if len(versions) != 1:
        raise RPBatchError("POLICY_VERSION_MIXED", f"batch spans policy versions {sorted(versions)}")
    bsz, t_len = len(episodes), max(ep.length for ep in episodes)
    n_max = max(ep.transitions[0].xyz_before.shape[0] for ep in episodes)
    f = torch.float32

    def full(rows: list[np.ndarray]) -> torch.Tensor:
        out = torch.zeros((bsz, t_len, n_max, 3), dtype=f)
        for bi, ep in enumerate(episodes):
            for ti, arr in enumerate(rows[bi]):
                out[bi, ti, :arr.shape[0]] = torch.as_tensor(np.asarray(arr, dtype=np.float32))
        return out

    def scalar(rows: list[list[float | None]], default: float = 0.0) -> torch.Tensor:
        out = torch.zeros((bsz, t_len), dtype=f)
        for bi, vals in enumerate(rows):
            for ti, v in enumerate(vals):
                out[bi, ti] = default if v is None or not np.isfinite(v) else float(v)
        return out

    mask = torch.zeros((bsz, t_len), dtype=torch.bool)
    cmask = torch.zeros((bsz, n_max, 3), dtype=torch.bool)
    for bi, ep in enumerate(episodes):
        mask[bi, :ep.length] = True
        active = np.asarray(ep.transitions[0].active_mask, dtype=bool)
        cmask[bi, :len(active)] = torch.as_tensor(active)[:, None].expand(-1, 3)
    rewards = scalar([[t.reward_total for t in ep.transitions] for ep in episodes])
    values = scalar([ep.values for ep in episodes])
    term = scalar([[t.terminated for t in ep.transitions] for ep in episodes]).bool()
    trunc = scalar([[t.truncated for t in ep.transitions] for ep in episodes]).bool()
    flow_t = torch.zeros((bsz, t_len, n_max, 3), dtype=f)
    flow_m = torch.zeros((bsz, t_len), dtype=torch.bool)
    for bi, ep in enumerate(episodes):
        for ti, tr in enumerate(ep.teacher_records):
            if tr is not None:
                flow_t[bi, ti, :tr.target_active_action.shape[0]] = torch.as_tensor(tr.target_active_action)
                flow_m[bi, ti] = True
    anchor_t = anchor_m = None
    if any(ep.anchor_means for ep in episodes):      # BC anchor targets (initial-actor mean at each step)
        anchor_t, anchor_m = torch.zeros_like(flow_t), torch.zeros_like(flow_m)
        for bi, ep in enumerate(episodes):
            for ti, arr in enumerate(ep.anchor_means):
                if arr is not None:
                    anchor_t[bi, ti, :arr.shape[0]] = torch.as_tensor(np.asarray(arr, dtype=np.float32))
                    anchor_m[bi, ti] = True
    bootstrap = values[torch.arange(bsz), (mask.sum(1) - 1).clamp(min=0)].clone()
    bootstrap = torch.where(trunc[torch.arange(bsz), (mask.sum(1) - 1).clamp(min=0)], bootstrap,
                            torch.zeros_like(bootstrap))
    adv, ret = compute_gae(rewards, values, term, trunc, gamma=config.gamma, lam=config.lam,
                           bootstrap_values=bootstrap, bootstrap_truncated=config.bootstrap_truncated,
                           mask=mask)
    old_logp = scalar([ep.log_probs for ep in episodes])
    adv_valid = adv[mask]
    adv_mean = float(adv_valid.mean()) if adv_valid.numel() else 0.0
    adv_std = float(adv_valid.var(unbiased=False).sqrt()) if adv_valid.numel() else 0.0
    return RPOnPolicyBatch(
        batch_id=batch_id, collection_policy_version=versions.pop(),
        actions=full([[t.action_sampled for t in ep.transitions] for ep in episodes]),
        old_mean=full([[t.action_mean_old for t in ep.transitions] for ep in episodes]),
        std=float(episodes[0].transitions[0].action_std_old.max()),
        old_log_prob=old_logp.detach(), anchor_log_prob=old_logp.clone().detach(),
        old_values=values.detach(), rewards=rewards, advantages=adv.detach(), returns=ret.detach(),
        mask=mask, component_mask=cmask, terminated=term, truncated=trunc, bootstrap_values=bootstrap,
        flow_targets=flow_t, flow_mask=flow_m, episode_ids=[ep.episode_id for ep in episodes],
        views=[[v for v in ep.actor_views] + [None] * (t_len - ep.length) for ep in episodes],
        critic_views=[[v for v in ep.critic_views] + [None] * (t_len - ep.length) for ep in episodes],
        role="ppo", order_seed=order_seed, meta={"reward_spec_sha256": episodes[0].reward_spec_sha256},
        advantage_mean=adv_mean, advantage_std=adv_std, anchor_targets=anchor_t, anchor_mask=anchor_m)


__all__ = ["BATCH_SCHEMA", "RPBatchError", "RPOnPolicyBatch", "build_batch"]

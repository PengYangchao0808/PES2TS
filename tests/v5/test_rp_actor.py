"""ResidualActor / RPActorCritic: parity, SO(3) equivariance, masks, frozen guards."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from pes2ts_v5.data.rp_views import ATOM_SCALARS, GLOBAL_SCALARS, build_actor_view
from pes2ts_v5.models.rp_rl import ResidualActor, RPActorCritic
from tests.v5.rp_testkit import intent, make_config, make_model, make_state


def _rotation_matrix(rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def _perturbed_xyz(seed: int) -> np.ndarray:
    rng = np.random.default_rng(1000 + seed)
    return np.array([[1.07, 0.0, 0.0], [0.0, 0.0, 0.0], [-1.30, 0.25, 0.0], [0.0, 1.40, 0.10]]) \
        + rng.normal(scale=0.05, size=(4, 3))


def _residual_actor(seed: int = 5) -> ResidualActor:
    return ResidualActor(n_atom_scalars=len(ATOM_SCALARS), n_global_scalars=len(GLOBAL_SCALARS), seed=seed)


def test_zero_init_residual_reproduces_reference_mean_exactly():
    model = make_model(make_config())
    view = build_actor_view(state=make_state(), intent=intent())
    out = model.act(view)
    ref = model.reference(view)
    assert torch.equal(out.residual, torch.zeros_like(out.residual))
    assert torch.equal(out.mean, ref.mean)
    assert torch.all(out.mean[3] == 0) and torch.all(out.sample[3] == 0)
    r = _residual_actor()(xyz=view.xyz, active_mask=view.active_mask, reference_mean=ref.mean,
                          previous_delta_eff=None, atom_scalars=view.atom_scalars,
                          global_scalars=view.global_scalars)
    assert torch.all(r == 0)


@pytest.mark.parametrize("seed", range(100))
def test_residual_is_so3_equivariant_and_translation_invariant(seed):
    rng = np.random.default_rng(seed)
    g = torch.Generator().manual_seed(seed)
    actor = _residual_actor(seed)
    with torch.no_grad():  # break the zero-init symmetry of the head
        actor.head.weight.copy_(torch.randn(actor.head.weight.shape, generator=g))
        actor.head.bias.copy_(torch.randn(actor.head.bias.shape, generator=g))
    view = build_actor_view(state=make_state(xyz=_perturbed_xyz(seed)), intent=intent())
    kw = dict(active_mask=view.active_mask,
              reference_mean=torch.randn(4, 3, generator=g) * 0.01 * view.active_mask[:, None],
              previous_delta_eff=torch.randn(4, 3, generator=g) * 0.01,
              atom_scalars=view.atom_scalars, global_scalars=view.global_scalars)
    base = actor(xyz=view.xyz, **kw)
    assert torch.all(base[~view.active_mask] == 0) and base.abs().max() > 0
    rot = torch.tensor(_rotation_matrix(rng), dtype=torch.float32)
    shift = torch.tensor(rng.normal(scale=3.0, size=3), dtype=torch.float32)
    moved = actor(xyz=view.xyz @ rot.T + shift, reference_mean=kw["reference_mean"] @ rot.T,
                  previous_delta_eff=kw["previous_delta_eff"] @ rot.T, active_mask=kw["active_mask"],
                  atom_scalars=kw["atom_scalars"], global_scalars=kw["global_scalars"])
    assert torch.allclose(moved, base @ rot.T, atol=1e-5)
    assert torch.allclose(actor(xyz=view.xyz + shift, **kw), base, atol=1e-5)


def test_non_active_outputs_are_exactly_zero_and_residual_is_bounded():
    cfg = make_config()
    model = make_model(cfg)
    with torch.no_grad():
        model.actor.head.weight.normal_(0.0, 50.0)
        model.actor.head.bias.normal_(0.0, 50.0)
    view = build_actor_view(state=make_state(), intent=intent())
    out = model.act(view)
    assert torch.all(out.residual[~view.active_mask] == 0)
    assert torch.all(out.mean[~view.active_mask] == 0) and torch.all(out.sample[~view.active_mask] == 0)
    assert torch.all(out.residual.abs() <= cfg.actor.u_max + 1e-6)


def test_frozen_parameters_are_excluded_from_optimizer_and_guarded():
    cfg = make_config()
    model = make_model(cfg)
    frozen = model.frozen_parameters()
    assert frozen and all(not p.requires_grad for p in frozen)
    trainable_ids = {id(p) for p in model.trainable_parameters()}
    groups = model.parameter_groups(cfg.ppo.actor_lr, cfg.ppo.critic_lr)
    assert [g["name"] for g in groups] == ["actor", "critic"]
    assert [g["lr"] for g in groups] == [cfg.ppo.actor_lr, cfg.ppo.critic_lr]
    opt_ids = {id(p) for g in groups for p in g["params"]}
    assert not (opt_ids & {id(p) for p in frozen}) and opt_ids == trainable_ids
    # a non-zero gradient on a frozen leaf is refused by the post-backward assertion
    p = model.reference_move.proj
    p.grad = torch.ones_like(p)
    with pytest.raises(Exception, match="FROZEN_GRADIENT"):
        model.assert_frozen_gradients_clean()
    p.grad = None
    # a normal PPO backward leaves frozen grads None and trainable grads finite
    view = build_actor_view(state=make_state(), intent=intent())
    out = model.act(view)
    ev = model.evaluate(view, out.sample)
    (-ev.log_prob).backward()
    model.assert_frozen_gradients_clean()
    assert all(p.grad is None for p in frozen)
    assert model.actor.head.weight.grad is not None and torch.any(model.actor.head.weight.grad != 0)
    assert model.actor.fc1.weight.grad is not None and torch.all(model.actor.fc1.weight.grad == 0)  # zero head


def test_policy_version_tracks_actor_only_and_describe():
    model = make_model(make_config())
    v0 = model.policy_version
    with torch.no_grad():
        model.critic.mlp[1].weight.add_(1.0)
    assert model.policy_version == v0
    with torch.no_grad():
        model.actor.head.bias.add_(1e-3)
    assert model.policy_version != v0
    d = model.describe()
    assert d["capability"]["kind"] == "dummy" and d["n_frozen_params"] > 0


def _real_model(cfg):
    from pes2ts_v5.models.dual_decoder.model import DualDecoderModel
    from pes2ts_v5.models.rp_rl import FrozenReferenceMove

    torch.manual_seed(17)
    ref = FrozenReferenceMove(DualDecoderModel.build(seed=17, active_track="move", qc_schema="eg11"))
    return RPActorCritic.build(reference_move=ref, process_reference=None, actor_config=cfg.actor,
                               critic_config=cfg.critic)


def test_real_dual_decoder_reference_adapter_parity_hooks_and_checkpoint(tmp_path):
    cfg = make_config()
    model = _real_model(cfg)
    ref = model.reference_move
    assert ref.kind == "dual_decoder" and len(ref.reference_sha256) == 64
    assert all(not p.requires_grad for p in ref.parameters())
    view = build_actor_view(state=make_state(), intent=intent())
    out = model.act(view)
    r = ref(view.forward_view, active_mask=view.active_mask)
    assert torch.equal(out.mean, r.mean) and r.n_dropped == 0 and r.graph_z.shape == (1, 64)
    assert r.node_h.shape == (4, 48) and not r.mean.requires_grad
    assert model.describe()["capability"]["move_reference_sha256"] == ref.reference_sha256
    # autograd that reaches a frozen inner module is refused by its backward hook
    leak = next(p for p in ref.model.encoder.backbone.parameters())
    leak.requires_grad_(True)
    try:
        with pytest.raises(Exception, match="frozen"):
            with torch.enable_grad():
                ref.model.encoder.backbone.elem_emb
                pos = view.forward_view["pos"].clone().requires_grad_(True)
                packet = ref.model.encoder({**view.forward_view, "pos": pos})
                packet.node_h.sum().backward()
    finally:
        leak.requires_grad_(False)
    # checkpoint round trip is strict, hashed and refuses a different reference
    path = tmp_path / "ck.pt"
    info = model.save_checkpoint(path, iteration=3)
    with torch.no_grad():
        model.actor.head.bias.add_(0.5)
    assert model.policy_version != info["policy_version"]
    extra = model.load_checkpoint(path)
    assert extra["iteration"] == 3 and model.policy_version == info["policy_version"]
    other = _real_model(cfg)
    with torch.no_grad():
        other.reference_move.model.encoder.backbone.elem_emb.weight.add_(1.0)
    other._frozen_sha256 = __import__("pes2ts_v5.models.dual_decoder.coarse_encoder",
                                      fromlist=["state_dict_sha256"]).state_dict_sha256(
        {k: v for k, v in other.state_dict().items() if not k.startswith(("actor.", "critic."))})
    with pytest.raises(Exception, match="FROZEN_MISMATCH"):
        other.load_checkpoint(path)

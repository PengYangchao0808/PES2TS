"""RP-RL model package (V7.0): masked Gaussian, frozen reference + residual actor, critic."""

from pes2ts_v5.models.rp_rl.actor import (
    DummyReferenceMove,
    FrozenReferenceMove,
    ResidualActor,
    RPActorError,
    RPPolicyOutput,
    RPReferenceOutput,
    make_policy_output,
    policy_version_of,
)
from pes2ts_v5.models.rp_rl.critic import PRIVILEGED_SCALARS, RPCritic
from pes2ts_v5.models.rp_rl.distribution import MaskedGaussian, masked_gaussian_kl
from pes2ts_v5.models.rp_rl.model import RPActorCritic

__all__ = [
    "MaskedGaussian", "masked_gaussian_kl", "ResidualActor", "RPPolicyOutput",
    "RPReferenceOutput", "FrozenReferenceMove", "DummyReferenceMove", "RPActorError",
    "make_policy_output", "policy_version_of", "RPCritic", "PRIVILEGED_SCALARS",
    "RPActorCritic",
]

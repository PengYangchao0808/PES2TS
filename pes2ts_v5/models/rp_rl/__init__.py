"""RP-RL model package (V7.0): masked Gaussian, frozen reference + residual actor, critic."""

import types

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

# Re-export facade: the public surface is every public non-module name bound above.
__all__ = [name for name, value in vars().items() if not name.startswith("_") and not isinstance(value, types.ModuleType)]

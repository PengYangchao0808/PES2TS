"""Named, registered loss components for the V5.6 training engine.

``loss.components`` in an experiment YAML resolves here; the implemented terms
reuse the existing masked multi-task math in :mod:`pes2ts_v5.models.heads`.
"""

import types

from pes2ts_v5.losses.components import (
    LEGACY_KEYS,
    MoveHuber,
    PhysicsResidual,
    ProcessCE,
    ProgressHuber,
    TrustBCE,
    WeightedSumLoss,
    build_weighted_loss_from_config,
    legacy_loss_weights,
)
from pes2ts_v5.losses.registry import (
    LOSS_REGISTRY,
    LossNotImplementedError,
    LossSpec,
    LossTerm,
    build_components,
    build_loss,
    describe_losses,
    list_losses,
    register_loss,
)

# Re-export facade: the public surface is every public non-module name bound above.
__all__ = [name for name, value in vars().items() if not name.startswith("_") and not isinstance(value, types.ModuleType)]

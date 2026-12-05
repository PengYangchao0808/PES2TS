"""Models: unified Encoder / memory Core / prediction Heads (V5.6)."""
import types

from pes2ts_v5.models.cores import (
    CORE_META,
    CORE_REGISTRY,
    CoreBase,
    build_core,
    count_params,
    resolve_core_config,
)
from pes2ts_v5.models.encoders import (
    DescriptorEncoder,
    StarEGNNv2Encoder,
    build_encoder,
)
from pes2ts_v5.models.heads import MultiHead, compute_losses
from pes2ts_v5.models.v5_model import V5Model, build_v5_model

# Re-export facade: the public surface is every public non-module name bound above.
__all__ = [name for name, value in vars().items() if not name.startswith("_") and not isinstance(value, types.ModuleType)]

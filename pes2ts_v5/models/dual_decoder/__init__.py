"""V6.1 dual-decoder model package (A0 encoder + bridge + M1/P3 + QC view)."""

import types

from pes2ts_v5.models.dual_decoder.coarse_encoder import CoarseEncoder
from pes2ts_v5.models.dual_decoder.contracts import (
    DecoderContextV1,
    DecoderQCInputsV1,
    DualDecoderError,
    MoveContextV1,
    ProcessContextV1,
    ProcessResidual,
)
from pes2ts_v5.models.dual_decoder.graph_gnn import ProcessLatentGraphGNN
from pes2ts_v5.models.dual_decoder.latent_bridge import LatentBridge
from pes2ts_v5.models.dual_decoder.model import DualDecoderModel
from pes2ts_v5.models.dual_decoder.residual_mlp import ResidualMLPMoveDecoder

# Re-export facade: the public surface is every public non-module name bound above.
__all__ = [name for name, value in vars().items() if not name.startswith("_") and not isinstance(value, types.ModuleType)]

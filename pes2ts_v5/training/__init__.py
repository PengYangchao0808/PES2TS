"""Training package: the single trainer, callbacks, and config-driven sweep."""

import types

from pes2ts_v5.training._util import resolve_device, set_seed, weights_sha256
from pes2ts_v5.training.callbacks import (
    CALLBACK_REGISTRY,
    Callback,
    TrainerState,
    available_callbacks,
    build_callbacks,
)
from pes2ts_v5.training.sweep import build_dataset, load_config, run_sweep
from pes2ts_v5.training.trainer import TrainConfig, V5Trainer

# Re-export facade: the public surface is every public non-module name bound above.
__all__ = [name for name, value in vars().items() if not name.startswith("_") and not isinstance(value, types.ModuleType)]

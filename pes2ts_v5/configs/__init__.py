"""Experiment configuration contract (Pydantic v2) — the only YAML schema.

``config/experiments/*.yaml`` -> :func:`load_experiment_config` ->
:class:`ExperimentConfig`; see :mod:`pes2ts_v5.configs.schema` for the contract
(runnable configs live under ``config/experiments/``, e.g.
``v56_baseline_gru.yaml``).
"""

import types

from pes2ts_v5.configs.schema import (
    SCHEMA_NAME,
    SYNTHETIC_SPLIT_POLICIES,
    ConfigError,
    CoreConfig,
    DataConfig,
    EvalConfig,
    ExperimentConfig,
    HeadConfig,
    LossComponent,
    LossConfig,
    ModelConfig,
    OptimizerConfig,
    TrainingConfig,
    config_hash,
    config_to_dict,
    load_experiment_config,
)

# Re-export facade: the public surface is every public non-module name bound above.
__all__ = [name for name, value in vars().items() if not name.startswith("_") and not isinstance(value, types.ModuleType)]

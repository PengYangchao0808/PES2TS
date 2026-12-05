"""Evaluation utilities for V5.6 (offline single-step / rollout / cost)."""
import types

from pes2ts_v5.evaluation.cpu_benchmark import benchmark_cpu_inference
from pes2ts_v5.evaluation.irregular_sampling import evaluate_irregular_sampling
from pes2ts_v5.evaluation.ood import evaluate_ood
from pes2ts_v5.evaluation.rollout_kinematic import run_kinematic_rollout
from pes2ts_v5.evaluation.rollout_q import run_rollout_q
from pes2ts_v5.evaluation.single_step import evaluate_model_batches, evaluate_single_step

# Re-export facade: the public surface is every public non-module name bound above.
__all__ = [name for name, value in vars().items() if not name.startswith("_") and not isinstance(value, types.ModuleType)]

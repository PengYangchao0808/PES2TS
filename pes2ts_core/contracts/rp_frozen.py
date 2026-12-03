"""Wave 0 frozen cross-module signatures (owner ruling 2026-12-03).

The six functions below are the only contract between the four Wave 1 work
streams (A physics, B teacher, C RL engine, D benchmark).  Their parameter
names, kinds and keyword-only placement are frozen here as data; every
implementation module calls :func:`assert_frozen_signature` in its tests so a
silent signature drift fails fast.  ``def``-level names are frozen — the
function *body* may be filled in later, and the return type may be refined
(widened) but never narrowed to an incompatible type.

Rule: A/B/C/D must not change these signatures; a needed change goes through
the Integrator and bumps ``FROZEN_SIGNATURES_VERSION``.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Final

FROZEN_SIGNATURES_VERSION: Final[str] = "rp_frozen_sigs_v1"

#: name -> tuple of (parameter, kind, keyword_only).  ``kind`` is the
#: ``inspect.Parameter.kind`` name.  ``"return"`` is documented separately.
FROZEN_SIGNATURES: Final[dict[str, tuple[tuple[str, str], ...]]] = {
    "select_active_core": (("reaction_graph", "POSITIONAL_OR_KEYWORD"),
                           ("atom_count", "KEYWORD_ONLY")),
    "build_relax_request": (("state", "POSITIONAL_OR_KEYWORD"),
                            ("action", "POSITIONAL_OR_KEYWORD"),
                            ("config", "POSITIONAL_OR_KEYWORD")),
    "relax_step": (("state", "POSITIONAL_OR_KEYWORD"),
                   ("action", "POSITIONAL_OR_KEYWORD"),
                   ("backend", "KEYWORD_ONLY"),
                   ("config", "KEYWORD_ONLY")),
    "teacher_at_step": (("reference", "POSITIONAL_OR_KEYWORD"),
                        ("trajectory_prefix", "POSITIONAL_OR_KEYWORD"),
                        ("alignment", "KEYWORD_ONLY")),
    "score_trajectory": (("trajectory", "POSITIONAL_OR_KEYWORD"),
                         ("reference", "POSITIONAL_OR_KEYWORD"),
                         ("alignment", "KEYWORD_ONLY")),
    "ppo_loss": (("batch", "POSITIONAL_OR_KEYWORD"),
                 ("new_policy", "KEYWORD_ONLY"),
                 ("values", "KEYWORD_ONLY"),
                 ("config", "KEYWORD_ONLY")),
}

FROZEN_RETURN_TYPES: Final[dict[str, str]] = {
    "select_active_core": "ActiveMask (numpy bool[N]; 0-based positions)",
    "build_relax_request": "dict (pes2ts_rp_relax_request_v1 payload)",
    "relax_step": "RPTransitionRecordV1",
    "teacher_at_step": "RPTeacherRecordV1",
    "score_trajectory": "RPCurveScoreV1 (dict payload with schema_version)",
    "ppo_loss": "RPLossBreakdown (loss tensor + named scalar statistics; no backward)",
}

#: Frozen input type names (logical types; see the contract for fields).
FROZEN_INPUT_TYPES: Final[dict[str, dict[str, str]]] = {
    "select_active_core": {"reaction_graph": "ReactionGraph (g1 reaction edit graph)",
                           "atom_count": "int"},
    "build_relax_request": {"state": "RPPhysicalStateV1", "action": "RPActionV1",
                            "config": "RPPhysicsConfigV1"},
    "relax_step": {"state": "RPPhysicalStateV1", "action": "RPActionV1",
                   "backend": "RelaxBackend", "config": "RPPhysicsConfigV1"},
    "teacher_at_step": {"reference": "IRCCurveBundle", "trajectory_prefix": "RPTrajectoryPrefix",
                        "alignment": "CausalAlignmentConfig"},
    "score_trajectory": {"trajectory": "RPTrajectory", "reference": "IRCCurveBundle",
                         "alignment": "GlobalAlignmentConfig"},
    "ppo_loss": {"batch": "RPOnPolicyBatch", "new_policy": "RPPolicyOutput",
                 "values": "Tensor", "config": "RPPOConfig"},
}

#: Extra keyword-only parameters with defaults that Wave 0 already froze on
#: top of the minimal signatures (identity plumbing; no semantics).
ALLOWED_EXTRA_KEYWORD_DEFAULTS: Final[frozenset[str]] = frozenset(
    {"attempt_id", "parent_attempt_id", "request_id", "parent_ref"}
)


class FrozenSignatureError(TypeError):
    """Raised when an implementation drifts from the frozen signature."""


def signature_issues(func: Callable[..., Any], name: str) -> list[str]:
    """Compare ``func`` against the frozen signature ``name``; return issues."""
    if name not in FROZEN_SIGNATURES:
        return [f"{name!r} is not a frozen signature"]
    try:
        sig = inspect.signature(func)
    except (TypeError, ValueError) as exc:
        return [f"cannot introspect {func!r}: {exc}"]
    params = list(sig.parameters.values())
    issues: list[str] = []
    frozen = FROZEN_SIGNATURES[name]
    for (pname, kind), actual in zip(frozen, params):
        if actual.name != pname:
            issues.append(f"parameter {actual.name!r} should be {pname!r}")
        if actual.kind.name != kind:
            issues.append(f"parameter {pname!r} kind {actual.kind.name} != {kind}")
    if len(params) < len(frozen):
        issues.append(f"missing parameters: {[p for p, _ in frozen[len(params):]]}")
    for actual in params[len(frozen):]:
        allowed = ALLOWED_EXTRA_KEYWORD_DEFAULTS if name == "build_relax_request" else set()
        if actual.kind.name != "KEYWORD_ONLY" or actual.name not in allowed or (
            actual.default is inspect.Parameter.empty
        ):
            issues.append(f"unexpected extra parameter {actual.name!r}")
    return issues


def assert_frozen_signature(func: Callable[..., Any], name: str) -> None:
    issues = signature_issues(func, name)
    if issues:
        raise FrozenSignatureError(f"{name}: " + "; ".join(issues))


__all__ = [
    "ALLOWED_EXTRA_KEYWORD_DEFAULTS",
    "FROZEN_INPUT_TYPES",
    "FROZEN_RETURN_TYPES",
    "FROZEN_SIGNATURES",
    "FROZEN_SIGNATURES_VERSION",
    "FrozenSignatureError",
    "assert_frozen_signature",
    "signature_issues",
]

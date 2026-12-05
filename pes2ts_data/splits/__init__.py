"""R6 split firewall (Zone 2): policy loader plus pure guard functions.

Public API::

    from pes2ts_data.splits import (
        SplitPolicy, load_split_policy, validate_split_policy_doc,
        assert_no_family_leak, assert_sealed, check_split_frame,
        family_leaks, SplitViolation, SplitPolicyError,
    )
"""

from __future__ import annotations

import types

from .policy import (
    BASE_SPLIT_NAMES,
    CONFIRM_N,
    CONFIRM_SPLIT,
    REQUIRED_LAYERS,
    SPLIT_POLICY_SCHEMA_ID,
    TEST_SET_NAMES,
    ConfirmSpec,
    LayerSpec,
    RulesSpec,
    SplitPolicy,
    SplitPolicyError,
    SplitViolation,
    TestSetSpec,
    assert_no_family_leak,
    assert_sealed,
    check_split_frame,
    default_split_policy_path,
    family_leaks,
    load_split_policy,
    validate_split_policy_doc,
)

# Re-export facade: the public surface is every public non-module name bound above.
__all__ = [name for name, value in vars().items() if not name.startswith("_") and not isinstance(value, types.ModuleType) and name != "annotations"]

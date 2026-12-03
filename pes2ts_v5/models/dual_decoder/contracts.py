"""V6.1 dual-decoder contracts facade — contexts, packet and QC input view.

The definitions live in :mod:`pes2ts_v5.models.dual_decoder.records` (constants
+ dataclasses), :mod:`pes2ts_v5.models.dual_decoder.qc_inputs` (eg11 QC view)
and :mod:`pes2ts_v5.models.dual_decoder.validation` (exact validation); this
facade keeps the public import path stable.  Ported from the frozen V5.4.3
``v543/contracts.py``; the V6.1 extension is the fixed QC column order
``E, Fp, Fk[9], Fe`` (design §4).
"""

from pes2ts_v5.models.dual_decoder.qc_inputs import (
    DecoderQCInputsV1,
    group_switch_mask,
    masked_qc,
)
from pes2ts_v5.models.dual_decoder.records import (
    A_REF,
    CV_MAX,
    DECODER_CONTEXT_SCHEMA,
    DECODER_CONTEXT_TENSOR_FIELDS,
    EDGE_INPUT_DIM,
    EDGE_MSG_DIM,
    ELEM_DIM,
    GRAPH_COND_DIM,
    HIDDEN_DIM,
    HISTORICAL_M1_PARAMS,
    HISTORICAL_P3_PARAMS,
    KEY_EDGE_ATTR_DIM,
    KEY_V_CHANNELS,
    KEY_V_DIM,
    M1_PARAMS_EG11,
    MOVE_CONTEXT_FIELDS,
    MOVE_QC_DIM,
    MOVE_QC_GROUPS,
    NODE_FEATURE_DIM,
    P3_PARAMS_EG11,
    P3_PARAMS_EG11_ES,
    PAIR_S_DIM,
    PRECISION_VERSION,
    PROCESS_CONTEXT_FIELDS,
    PROCESS_GRAPH_QC_COLUMNS,
    PROCESS_GRAPH_QC_DIM,
    PROCESS_GRAPH_QC_DIM_BY_SCHEMA,
    PROCESS_PAIR_QC_DIM,
    QC_ENERGY_REFERENCE_BY_SCHEMA,
    QC_GROUPS,
    QC_GROUPS_ALL,
    QC_GROUPS_BY_SCHEMA,
    QC_SCHEMAS,
    SUPERVISION_KEYS,
    Z_DIM,
    CoarsePacket,
    DecoderContextV1,
    DualDecoderError,
    MoveContextV1,
    ProcessContextV1,
    ProcessResidual,
    TrackIsolationError,
    process_graph_qc_dim,
    qc_groups_for_schema,
)
from pes2ts_v5.models.dual_decoder.validation import (
    validate_coarse_packet,
    validate_decoder_context,
)

__all__ = [
    "A_REF", "CV_MAX", "DECODER_CONTEXT_SCHEMA", "DECODER_CONTEXT_TENSOR_FIELDS",
    "DecoderContextV1", "DecoderQCInputsV1", "DualDecoderError", "EDGE_INPUT_DIM",
    "EDGE_MSG_DIM", "ELEM_DIM", "GRAPH_COND_DIM", "HIDDEN_DIM",
    "HISTORICAL_M1_PARAMS", "HISTORICAL_P3_PARAMS", "KEY_EDGE_ATTR_DIM",
    "KEY_V_CHANNELS", "KEY_V_DIM", "M1_PARAMS_EG11", "MOVE_CONTEXT_FIELDS",
    "MOVE_QC_DIM", "MOVE_QC_GROUPS", "MoveContextV1", "NODE_FEATURE_DIM",
    "P3_PARAMS_EG11", "P3_PARAMS_EG11_ES", "PAIR_S_DIM", "PRECISION_VERSION",
    "PROCESS_CONTEXT_FIELDS", "PROCESS_GRAPH_QC_DIM", "PROCESS_GRAPH_QC_COLUMNS",
    "PROCESS_GRAPH_QC_DIM_BY_SCHEMA", "PROCESS_PAIR_QC_DIM",
    "QC_ENERGY_REFERENCE_BY_SCHEMA",
    "ProcessContextV1", "ProcessResidual", "QC_GROUPS", "QC_GROUPS_ALL",
    "QC_GROUPS_BY_SCHEMA", "QC_SCHEMAS",
    "SUPERVISION_KEYS", "TrackIsolationError", "Z_DIM", "CoarsePacket",
    "group_switch_mask", "masked_qc", "process_graph_qc_dim",
    "qc_groups_for_schema",
    "validate_coarse_packet", "validate_decoder_context",
]

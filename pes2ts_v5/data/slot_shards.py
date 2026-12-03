"""Sharded slot storage — the W1/W2 interchange format for the QC sidecar.

Per-position ``.npz`` files do not scale to 1.15M positions (host commit
exhaustion); this facade re-exports the frozen shard format:

* :mod:`pes2ts_v5.data.slot_shard_format` — constants, ``DIGEST_RECIPE``,
  ``SLOT_CONTRACT`` (incl. the ``Fp/Fk/Fe`` hot-tensor layout), normalization;
* :mod:`pes2ts_v5.data.slot_shard_writer` — ``SlotShardWriter`` (atomic shards,
  incremental manifest, crash-resume);
* :mod:`pes2ts_v5.data.slot_shard_reader` — ``SlotShardStore`` /
  ``SlotShardReader`` / ``LegacySlotStore`` + :func:`read_slots`.

Nothing here imports torch, so the data zone may load this module directly.
"""

from pes2ts_v5.data.slot_shard_format import (
    CODE_DIRECTION,
    CONTRACT_ARRAY_NAMES,
    DEFAULT_SHARD_SIZE,
    DIGEST_RECIPE,
    DIRECTION_CODE,
    EVENT_ARRAY_NAMES,
    KEY_ARRAY_NAMES,
    KEY_BASIS_CHANNELS,
    LEGACY_SCHEMA,
    SCALAR_ARRAY_NAMES,
    SHARD_SCHEMA,
    SLOT_CONTRACT,
    SlotShardError,
    contract_digest,
    normalize_contract,
    sha256_file,
    stack_contracts,
)
from pes2ts_v5.data.slot_shard_reader import (
    LegacySlotStore,
    SlotShardReader,
    SlotShardStore,
    read_slots,
)
from pes2ts_v5.data.slot_shard_writer import HOT_LAYOUT, SlotShardWriter

__all__ = [
    "CODE_DIRECTION", "CONTRACT_ARRAY_NAMES", "DEFAULT_SHARD_SIZE",
    "DIGEST_RECIPE", "DIRECTION_CODE", "EVENT_ARRAY_NAMES", "HOT_LAYOUT",
    "KEY_ARRAY_NAMES", "KEY_BASIS_CHANNELS", "LEGACY_SCHEMA",
    "SCALAR_ARRAY_NAMES", "SHARD_SCHEMA", "SLOT_CONTRACT", "LegacySlotStore",
    "SlotShardError", "SlotShardReader", "SlotShardStore", "SlotShardWriter",
    "contract_digest", "normalize_contract", "read_slots", "sha256_file",
    "stack_contracts",
]

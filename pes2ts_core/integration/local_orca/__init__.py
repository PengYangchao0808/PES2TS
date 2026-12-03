"""Local ORCA 6.1.1 relax executor (real ``RelaxBackend`` for the V7.0 RP-RL loop).

Public surface: :class:`LocalOrcaRelaxBackend` (``name="local_orca_6_1_1"``,
``kind="real"``), the input compiler, the output parser and the evidence
validator.  Only :mod:`pes2ts_core.integration.local_orca.runner` starts a
process (argv-only, process-group discipline, ``truth_guard`` allowlisted).
"""

from pes2ts_core.integration.local_orca.parser import (
    ParsedOrcaRun,
    parse_engrad,
    parse_orca_output,
    parse_property,
)
from pes2ts_core.integration.local_orca.request_builder import (
    ORCA_VERSION,
    OrcaRequestError,
    build_orca_input,
    constraint_block,
    scratch_dirname,
)
from pes2ts_core.integration.local_orca.runner import (
    Launcher,
    NativeLauncher,
    OrcaSemaphore,
    RawRun,
    WslLauncher,
    default_launcher,
)
from pes2ts_core.integration.local_orca.validator import (
    LocalOrcaRelaxBackend,
    build_evidence,
    validate_evidence,
)

__all__ = [
    "ORCA_VERSION",
    "Launcher",
    "LocalOrcaRelaxBackend",
    "NativeLauncher",
    "OrcaRequestError",
    "OrcaSemaphore",
    "ParsedOrcaRun",
    "RawRun",
    "WslLauncher",
    "build_evidence",
    "build_orca_input",
    "constraint_block",
    "default_launcher",
    "parse_engrad",
    "parse_orca_output",
    "parse_property",
    "scratch_dirname",
    "validate_evidence",
]

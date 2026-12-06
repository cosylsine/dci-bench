from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "BENCHMARK_CONTRACT_VERSION",
    "CONTEXT_POLICY",
    "DISABLED_CAPABILITIES",
    "EXECUTION_POLICY",
    "FINAL_ANSWER_SCHEMA",
    "FAILURE_KINDS",
    "MAX_FINAL_OUTPUT_TOKENS",
    "MAX_AGENT_STEPS",
    "MAX_CORPUS_DOCUMENT_BYTES",
    "MAX_FINAL_REPAIR_TURNS",
    "MAX_SCRATCH_BYTES",
    "MAX_TOTAL_MODEL_TOKENS",
    "MAX_TRAJECTORY_TOKENS",
    "PI_FINAL_RESULT_VERSION",
    "QUERY_PROMPT_TEMPLATE",
    "REPAIR_PROMPT_TEMPLATE",
    "TASK_INSTRUCTION_TEMPLATE",
    "SAMPLE_TIMEOUT_SECONDS",
    "SYSTEM_PROMPT",
    "TRAJECTORY_SCHEMA_VERSION",
    "TERMINATION_CONDITION",
    "TOOL_ALLOWLIST",
    "TOOL_DEFINITIONS",
    "TOOL_RESULT_MAX_BYTES",
    "TOP_K",
    "protocol_contract",
]

_EXPORTED = frozenset(__all__)


def __getattr__(name: str) -> Any:
    if name in _EXPORTED:
        contracts = importlib.import_module("dci_bench.protocol.contracts")
        return getattr(contracts, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | _EXPORTED)

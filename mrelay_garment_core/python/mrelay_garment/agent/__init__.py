"""Agent-first natural-language pattern drafting & image-to-pattern package (DAG Layer L3).

Imports strictly from `catalog/`, `document/`, `ingest/`, and `fabrics.py`; never from `server/`, `studio/`, or `harness/`.
"""

from .copilot import CopilotTurnResult, GarmentCopilot
from .image_to_pattern import (
    GarmentVisualFeatures,
    ImageToPatternEngine,
    ImageToPatternResult,
    reconstruct_pattern_from_image,
)
from .intent_compiler import (
    STAGE_NAMES,
    CompiledPlan,
    compile_intent,
    resolve_edge_landmark,
    resolve_panel_landmark,
)
from .nl_parser import CANONICAL_FABRIC_PRESETS, DesignIntent, parse_nl_prompt
from .tools import (
    AGENT_TOOL_MAP,
    AGENT_TOOL_SPECS,
    AgentToolRegistry,
    dispatch_tool_call,
    get_tool_definitions,
)

__all__ = [
    "CANONICAL_FABRIC_PRESETS",
    "DesignIntent",
    "parse_nl_prompt",
    "STAGE_NAMES",
    "CompiledPlan",
    "compile_intent",
    "resolve_panel_landmark",
    "resolve_edge_landmark",
    "AGENT_TOOL_SPECS",
    "AGENT_TOOL_MAP",
    "AgentToolRegistry",
    "get_tool_definitions",
    "dispatch_tool_call",
    "GarmentVisualFeatures",
    "ImageToPatternResult",
    "ImageToPatternEngine",
    "reconstruct_pattern_from_image",
    "CopilotTurnResult",
    "GarmentCopilot",
]

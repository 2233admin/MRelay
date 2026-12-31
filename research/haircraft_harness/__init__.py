# SPDX-License-Identifier: GPL-3.0-or-later
"""HairCraft-Harness v3: Agent-Native Structured 3D Anime Hair Modeling, Detection & Pluggable RLVR Interface."""

from .schema import (
    ALLOWED_ARCHETYPES,
    ALLOWED_LAYERS,
    ALLOWED_PARTING_TYPES,
    ALLOWED_PROFILES,
    ALLOWED_STAGES,
    ALLOWED_ZONES,
    BaseVolumeSpec,
    ClumpSpec,
    HairBlueprint,
    HairCraftProgram,
    NormalProxySpec,
    SkullFrame,
    StageName,
    ToolAction,
    apply_action,
    validate_action,
)
from .geometry_engine import (
    CompiledClump,
    CompiledHairModel,
    compile_program_to_mesh,
    export_compiled_obj,
)
from .blender_compiler import compile_to_blender_py
from .som_renderer import render_som_diagnostic_panel
from .verifier import (
    DiagnosticIssue,
    DiagnosticReport,
    audit_against_gt_3d_offline,
    verify_program_stage,
)
from .env import HairCraftEnv, OpenAICompatVLMPolicy, BaseHairPolicy
from .tasks import (
    HairCraftTask,
    HeuristicBlueprintSearchPolicy,
    load_vrm_benchmark_tasks,
)

__version__ = "3.0.0"
SCHEMA_VERSION = "haircraft.v3"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "ALLOWED_ARCHETYPES",
    "ALLOWED_LAYERS",
    "ALLOWED_PARTING_TYPES",
    "ALLOWED_PROFILES",
    "ALLOWED_STAGES",
    "ALLOWED_ZONES",
    "SkullFrame",
    "HairBlueprint",
    "BaseVolumeSpec",
    "NormalProxySpec",
    "ClumpSpec",
    "HairCraftProgram",
    "ToolAction",
    "StageName",
    "validate_action",
    "apply_action",
    "CompiledClump",
    "CompiledHairModel",
    "compile_program_to_mesh",
    "export_compiled_obj",
    "compile_to_blender_py",
    "render_som_diagnostic_panel",
    "DiagnosticIssue",
    "DiagnosticReport",
    "verify_program_stage",
    "audit_against_gt_3d_offline",
    "HairCraftEnv",
    "BaseHairPolicy",
    "OpenAICompatVLMPolicy",
    "HairCraftTask",
    "load_vrm_benchmark_tasks",
    "HeuristicBlueprintSearchPolicy",
]

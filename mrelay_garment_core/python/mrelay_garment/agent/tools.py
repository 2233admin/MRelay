"""14 semantic Agent tools aligned 1-to-1 to MD/CLO Stages 1-7 with JSON Schema, OpenAI, and MCP adapters.

Strict DAG Layer L3 (`agent`): imports only from `catalog/`, `document/`, `fabrics.py`, `.intent_compiler`, and stdlib.
Zero imports from `server/`, `studio/`, `harness/`, or `blocks.py`.
"""

from __future__ import annotations

import copy
from typing import Any

from ..catalog.garments import OUTFIT_TEMPLATES
from ..catalog.measurements import DRAFTING_PROFILES, SIZE_GRADE_SCALE
from ..document.commands import (
    CommandBus,
    CommandResult,
    SUPPORTED_EDIT_PANEL_OPS,
)
from ..document.project import GarmentProject
from .intent_compiler import STAGE_NAMES, resolve_edge_landmark, resolve_panel_landmark
from .nl_parser import CANONICAL_FABRIC_PRESETS

_TEMPLATES_LIST = list(OUTFIT_TEMPLATES)
_PROFILES_LIST = sorted(DRAFTING_PROFILES.keys())
_ALPHA_SIZES = list(SIZE_GRADE_SCALE.keys())
_FABRICS_LIST = list(CANONICAL_FABRIC_PRESETS)
_EDIT_OPS_LIST = sorted(SUPPORTED_EDIT_PANEL_OPS)

AGENT_TOOL_SPECS: tuple[dict[str, Any], ...] = (
    # ------------------------------------------------------------------
    # Stage 1: Avatar & Size
    # ------------------------------------------------------------------
    {
        "name": "set_avatar_measurements",
        "stage": 1,
        "stage_name": STAGE_NAMES[1],
        "command_types": ["set_avatar"],
        "description": (
            "Stage 1 (Avatar & Size): Configure avatar drafting profile (womens_bunka, mens, "
            "knit_negative_ease, stylized_anime), CN GB/T 1335 or alpha size code (e.g. 165/84A, 175/92A, M), "
            "and optional custom body measurements (bust, waist, hip, height, etc. in cm or m)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "profile": {"type": "string", "enum": _PROFILES_LIST},
                "size": {"type": "string", "description": "CN code (e.g. 165/84A, 175/92A) or alpha size (XS-XL)."},
                "measurements": {
                    "type": "object",
                    "description": "Anthropometric overrides (e.g. bust, waist, hip, front_length, arm_length).",
                    "additionalProperties": {"type": ["number", "string"]},
                },
            },
            "additionalProperties": False,
        },
    },
    # ------------------------------------------------------------------
    # Stage 2: 2D Block / Import
    # ------------------------------------------------------------------
    {
        "name": "create_garment_from_template",
        "stage": 2,
        "stage_name": STAGE_NAMES[2],
        "command_types": ["create_garment"],
        "description": (
            "Stage 2 (2D Block / Import): Draft a complete ready-to-drape 2D garment block and seam topology "
            "from one of the 6 canonical outfit templates."
        ),
        "parameters": {
            "type": "object",
            "required": ["template"],
            "properties": {
                "template": {"type": "string", "enum": _TEMPLATES_LIST},
                "profile": {"type": "string", "enum": _PROFILES_LIST},
                "size": {"type": "string", "description": "CN size code (e.g. 165/84A) or XS-XL."},
                "fabric": {"type": "string", "enum": _FABRICS_LIST},
                "measurements": {
                    "type": "object",
                    "additionalProperties": {"type": ["number", "string"]},
                },
                "particle_distance_mm": {"type": "number", "minimum": 8.0, "maximum": 80.0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "import_pattern_file",
        "stage": 2,
        "stage_name": STAGE_NAMES[2],
        "command_types": ["import_pattern"],
        "description": (
            "Stage 2 (2D Block / Import): Import 2D pattern panels or grading rules from AAMA/ASTM DXF, "
            "ASTM RUL grading rule table, or 3D OBJ UV islands."
        ),
        "parameters": {
            "type": "object",
            "required": ["format", "content_or_path"],
            "properties": {
                "format": {"type": "string", "enum": ["dxf", "rul", "obj"]},
                "content_or_path": {"type": "string", "minLength": 1},
                "panel_id": {"type": "string", "default": "*"},
                "fabric": {"type": "string", "enum": _FABRICS_LIST},
                "pd_mm": {"type": "number", "minimum": 8.0, "maximum": 80.0},
                "uv_scale_m": {"type": "number", "exclusiveMinimum": 0.0},
            },
            "additionalProperties": False,
        },
    },
    # ------------------------------------------------------------------
    # Stage 3: 2D Pattern Styling
    # ------------------------------------------------------------------
    {
        "name": "adjust_garment_fit",
        "stage": 3,
        "stage_name": STAGE_NAMES[3],
        "command_types": ["adjust_fit"],
        "description": (
            "Stage 3 (2D Pattern Styling): Parametrically adjust garment ease and dimensions in cm "
            "(waist, bust, hip, hem length, sleeve length) or scale_u/scale_v across target panels."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "panel_ids": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ]
                },
                "waist_delta_cm": {"type": "number", "minimum": -30.0, "maximum": 30.0},
                "bust_delta_cm": {"type": "number", "minimum": -30.0, "maximum": 30.0},
                "hip_delta_cm": {"type": "number", "minimum": -30.0, "maximum": 30.0},
                "length_delta_cm": {"type": "number", "minimum": -40.0, "maximum": 40.0},
                "sleeve_delta_cm": {"type": "number", "minimum": -30.0, "maximum": 30.0},
                "scale_u": {"type": "number", "exclusiveMinimum": 0.0},
                "scale_v": {"type": "number", "exclusiveMinimum": 0.0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "edit_panel_geometry",
        "stage": 3,
        "stage_name": STAGE_NAMES[3],
        "command_types": ["edit_panel"],
        "description": (
            "Stage 3 (2D Pattern Styling): Execute any of the 43 Rust B-Rep / CAD geometry operations "
            "(cut_and_sew, merge_panels, unfold, symmetric_clone, add_edge_dart, rotate_dart, "
            "slash_and_spread, promote_to_brep, trace_internal_shape, convert_line_to_hole, etc.) "
            "with automatic seam topology remapping."
        ),
        "parameters": {
            "type": "object",
            "required": ["op"],
            "properties": {
                "panel_id": {"type": "string", "default": "*"},
                "op": {"type": "string", "enum": _EDIT_OPS_LIST},
                "args": {"type": "object"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "add_garment_component",
        "stage": 3,
        "stage_name": STAGE_NAMES[3],
        "command_types": ["add_component"],
        "description": (
            "Stage 3 (2D Pattern Styling): Add a semantic garment component (patch_pocket, collar, "
            "sleeve, dart, or pleats) onto a target panel or landmark with automatic internal-line or boundary seams."
        ),
        "parameters": {
            "type": "object",
            "required": ["component"],
            "properties": {
                "component": {"type": "string", "enum": ["patch_pocket", "collar", "sleeve", "dart", "pleats"]},
                "target_panel": {"type": "string"},
                "panel_id": {"type": "string"},
                "style": {"type": "string"},
                "side": {"type": "string", "enum": ["left", "right", "center"]},
                "kind": {"type": "string"},
                "width_m": {"type": "number", "exclusiveMinimum": 0.0},
                "height_m": {"type": "number", "exclusiveMinimum": 0.0},
                "center_u": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "center_v": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "edge_name": {"type": "string"},
                "dart_width_m": {"type": "number", "exclusiveMinimum": 0.0},
                "dart_depth_m": {"type": "number", "exclusiveMinimum": 0.0},
                "pleat_type": {"type": "string", "enum": ["knife", "box", "inverted", "accordion", "sunburst"]},
                "pleat_count": {"type": "integer", "minimum": 1, "maximum": 40},
                "add_to_existing": {"type": "boolean"},
                "auto_sew": {"type": "boolean"},
                "fabric": {"type": "string", "enum": _FABRICS_LIST},
            },
            "additionalProperties": True,
        },
    },
    {
        "name": "set_seam_allowance_and_notches",
        "stage": 3,
        "stage_name": STAGE_NAMES[3],
        "command_types": ["set_seam_allowance", "add_notch"],
        "description": (
            "Stage 3 (2D Pattern Styling): Set Cut/Sew seam allowance in mm (default and per-edge overrides) "
            "and/or place alignment notches along named panel edges."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "panel_ids": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ]
                },
                "default_mm": {"type": "number", "minimum": 0.0, "maximum": 100.0},
                "edge_overrides": {
                    "type": "object",
                    "additionalProperties": {"type": "number", "minimum": 0.0},
                },
                "notches": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["panel_id", "edge_name"],
                        "properties": {
                            "panel_id": {"type": "string"},
                            "edge_name": {"type": "string"},
                            "t": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
                            "shape": {"type": "string", "enum": ["slit", "v_notch", "t_notch", "castle"], "default": "slit"},
                            "depth_mm": {"type": "number", "minimum": 0.5, "maximum": 20.0, "default": 4.0},
                        },
                    },
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "walk_and_true_edges",
        "stage": 3,
        "stage_name": STAGE_NAMES[3],
        "command_types": ["walk_edges"],
        "description": (
            "Stage 3 (2D Pattern Styling): Walk two mating pattern edges to measure arc-length mismatch (mm) "
            "and optionally true the mobile edge length to match the stationary edge."
        ),
        "parameters": {
            "type": "object",
            "required": ["panel_a", "edge_a", "panel_b", "edge_b"],
            "properties": {
                "panel_a": {"type": "string"},
                "edge_a": {"type": "string"},
                "panel_b": {"type": "string"},
                "edge_b": {"type": "string"},
                "u_walk": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.5},
                "true_mobile": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    # ------------------------------------------------------------------
    # Stage 4: Sewing & Arrange
    # ------------------------------------------------------------------
    {
        "name": "manage_seams_and_trims",
        "stage": 4,
        "stage_name": STAGE_NAMES[4],
        "command_types": ["manage_seam", "arrange_panel", "add_trim"],
        "description": (
            "Stage 4 (Sewing & Arrange): Add, update, remove, reverse, or notch-sync M:N/internal seams; "
            "configure 7-BV mannequin panel arrangement; or attach trims (buttons, piping, zippers)."
        ),
        "parameters": {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["add_seam", "upsert_seam", "remove_seam", "reverse_seam", "sync_notches", "arrange_panel", "add_trim"],
                },
                "seam_id": {"type": "string"},
                "panel_a": {"type": "string"},
                "edge_a": {"type": "string"},
                "panel_b": {"type": "string"},
                "edge_b": {"type": "string"},
                "side_m": {"type": "array", "items": {"type": "object"}},
                "side_n": {"type": "array", "items": {"type": "object"}},
                "seam_type": {"type": "string", "enum": ["flat", "turned", "custom"]},
                "reverse": {"type": "string", "enum": ["auto", "forward", "reversed"]},
                "panel_id": {"type": "string"},
                "arrange": {"type": "object"},
                "merge": {"type": "boolean"},
                "trim": {"type": "object"},
            },
            "additionalProperties": True,
        },
    },
    # ------------------------------------------------------------------
    # Stage 5: Fabric & Drape
    # ------------------------------------------------------------------
    {
        "name": "assign_fabric_and_zones",
        "stage": 5,
        "stage_name": STAGE_NAMES[5],
        "command_types": ["assign_fabric"],
        "description": (
            "Stage 5 (Fabric & Drape): Assign one of the 10 calibrated Rust FabricPhysicsV2 presets "
            "(or a custom physics dict) and/or attach Bond/Skive/Tack local interfacing zones to panels."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "panel_ids": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ]
                },
                "fabric": {
                    "oneOf": [
                        {"type": "string", "enum": _FABRICS_LIST},
                        {"type": "object"},
                    ]
                },
                "zone": {"type": "object"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "simulate_drape",
        "stage": 5,
        "stage_name": STAGE_NAMES[5],
        "command_types": ["simulate_drape"],
        "description": (
            "Stage 5 (Fabric & Drape): Run 3D cloth physics simulation in the Rust solver "
            "(AVBD/SchurVBD/PAA-VBD or XPBD) on the procedural avatar and cache 3D mesh + strain diagnostics."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "solver_paradigm": {"type": "string", "enum": ["avbd_schur_paa", "xpbd_legacy"]},
                "contact_mode": {
                    "type": "string",
                    "enum": ["layer_shock_legacy", "barrier_filtered_thickness", "barrier_free_ccd", "long_range_smooth_diff"],
                },
                "steps": {"type": "integer", "minimum": 1, "maximum": 120, "default": 10},
                "substeps": {"type": "integer", "minimum": 1, "maximum": 32, "default": 4},
                "particle_distance_mm": {"type": "number", "minimum": 8.0, "maximum": 80.0},
                "two_stage_weld": {"type": "boolean", "default": True},
            },
            "additionalProperties": False,
        },
    },
    # ------------------------------------------------------------------
    # Stage 6: Fit Inspection & History
    # ------------------------------------------------------------------
    {
        "name": "inspect_fit_diagnostics",
        "stage": 6,
        "stage_name": STAGE_NAMES[6],
        "command_types": ["inspect_diagnostics"],
        "description": (
            "Stage 6 (Fit Inspection): Inspect Ruppert CDT mesh quality (min angle, slivers), "
            "anthropometric wearability gate, and 3D drape metrics (penetration mm, seam gap mm, strain %)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "include_mesh_quality": {"type": "boolean", "default": True},
                "include_wearability": {"type": "boolean", "default": True},
                "panel_id": {"type": "string", "default": "*"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "undo_or_rollback",
        "stage": 6,
        "stage_name": STAGE_NAMES[6],
        "command_types": ["undo", "redo", "rollback"],
        "description": (
            "Stage 6 (Fit Inspection): Undo or redo N steps in the deterministic SHA-256 history stack, "
            "or roll back directly to a specific history index or state_hash prefix."
        ),
        "parameters": {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {"type": "string", "enum": ["undo", "redo", "rollback"]},
                "steps": {"type": "integer", "minimum": 1, "maximum": 50, "default": 1},
                "index": {"type": "integer", "minimum": 0},
                "state_hash": {"type": "string", "minLength": 4},
            },
            "additionalProperties": False,
        },
    },
    # ------------------------------------------------------------------
    # Stage 7: Grade & Export
    # ------------------------------------------------------------------
    {
        "name": "grade_and_export_deliverables",
        "stage": 7,
        "stage_name": STAGE_NAMES[7],
        "command_types": ["grade_and_export"],
        "description": (
            "Stage 7 (Grade & Export): Grade the garment across target sizes (e.g. XS-XL or S/M/L) and export "
            "production deliverables: AAMA/ASTM DXF (Layer 1 Cut + Layer 14 Sew), ASTM RUL, 3D OBJ, .mrproj, and Spec JSON."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "sizes": {"type": "array", "items": {"type": "string"}, "minItems": 1},
                "formats": {
                    "type": "array",
                    "items": {"type": "string", "enum": ["dxf", "rul", "obj", "mrproj", "spec_json"]},
                    "minItems": 1,
                },
                "output_dir": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
)

AGENT_TOOL_MAP: dict[str, dict[str, Any]] = {spec["name"]: spec for spec in AGENT_TOOL_SPECS}


def get_tool_definitions(format: str = "json_schema") -> list[dict[str, Any]]:
    """Export all 14 semantic Agent tool schemas in `json_schema`, `openai`, or `mcp` format."""
    fmt = str(format or "json_schema").strip().lower()
    if fmt == "json_schema":
        return [
            {
                "name": s["name"],
                "stage": s["stage"],
                "stage_name": s["stage_name"],
                "command_types": list(s["command_types"]),
                "description": s["description"],
                "parameters": copy.deepcopy(s["parameters"]),
            }
            for s in AGENT_TOOL_SPECS
        ]
    if fmt == "openai":
        return [
            {
                "type": "function",
                "function": {
                    "name": s["name"],
                    "description": s["description"],
                    "parameters": copy.deepcopy(s["parameters"]),
                },
            }
            for s in AGENT_TOOL_SPECS
        ]
    if fmt == "mcp":
        return [
            {
                "name": s["name"],
                "description": s["description"],
                "inputSchema": copy.deepcopy(s["parameters"]),
                "annotations": {
                    "stage": s["stage"],
                    "stage_name": s["stage_name"],
                    "command_types": list(s["command_types"]),
                },
            }
            for s in AGENT_TOOL_SPECS
        ]
    raise ValueError(f"Unsupported tool schema format '{format}'. Expected json_schema|openai|mcp.")


def _resolve_optional_panel(project: GarmentProject, panel_ref: str | None) -> str | None:
    if panel_ref is None or panel_ref == "*":
        return panel_ref
    ids = project.panel_ids()
    if panel_ref in ids:
        return panel_ref
    return resolve_panel_landmark(panel_ref, ids)


def dispatch_tool_call(
    project: GarmentProject,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
    bus: CommandBus | None = None,
) -> CommandResult:
    """Dispatch one of the 14 high-level semantic Agent tools onto `project` via `CommandBus`."""
    name = str(tool_name or "").strip()
    if name not in AGENT_TOOL_MAP:
        raise ValueError(
            f"Unknown agent tool '{tool_name}'. Available ({len(AGENT_TOOL_SPECS)}): {list(AGENT_TOOL_MAP)}"
        )
    args = dict(arguments or {})
    cbus = bus if bus is not None else CommandBus()

    if name == "set_avatar_measurements":
        return cbus.execute(project, {"type": "set_avatar", **args})

    if name == "create_garment_from_template":
        return cbus.execute(project, {"type": "create_garment", **args})

    if name == "import_pattern_file":
        return cbus.execute(project, {"type": "import_pattern", **args})

    if name == "adjust_garment_fit":
        return cbus.execute(project, {"type": "adjust_fit", **args})

    if name == "edit_panel_geometry":
        pid = _resolve_optional_panel(project, args.get("panel_id", "*")) or "*"
        payload = {"type": "edit_panel", "panel_id": pid, "op": args["op"], "args": dict(args.get("args") or {})}
        return cbus.execute(project, payload)

    if name == "add_garment_component":
        payload = {"type": "add_component", **args}
        if payload.get("target_panel"):
            payload["target_panel"] = _resolve_optional_panel(project, str(payload["target_panel"]))
        return cbus.execute(project, payload)

    if name == "set_seam_allowance_and_notches":
        has_sa = args.get("default_mm") is not None or bool(args.get("edge_overrides"))
        notches = list(args.get("notches") or [])
        if not has_sa and not notches:
            raise ValueError("set_seam_allowance_and_notches requires default_mm, edge_overrides, and/or notches.")

        sa_res: CommandResult | None = None
        if has_sa:
            sa_cmd: dict[str, Any] = {"type": "set_seam_allowance"}
            if "panel_ids" in args:
                sa_cmd["panel_ids"] = args["panel_ids"]
            if args.get("default_mm") is not None:
                sa_cmd["default_mm"] = args["default_mm"]
            if args.get("edge_overrides"):
                sa_cmd["edge_overrides"] = args["edge_overrides"]
            sa_res = cbus.execute(project, sa_cmd)

        notch_results: list[dict[str, Any]] = []
        last_res = sa_res
        for n in notches:
            pid = _resolve_optional_panel(project, str(n["panel_id"])) or project.panel_ids()[0]
            edge_name = resolve_edge_landmark(str(n["edge_name"]), project.named_edges(pid))
            n_cmd = {
                "type": "add_notch",
                "panel_id": pid,
                "edge_name": edge_name,
                "t": float(n.get("t", 0.5)),
                "shape": str(n.get("shape", "slit")),
                "depth_mm": float(n.get("depth_mm", 4.0)),
            }
            last_res = cbus.execute(project, n_cmd)
            notch_results.append(last_res.data)

        assert last_res is not None
        if sa_res is not None and notch_results:
            return CommandResult(
                ok=True,
                command="set_seam_allowance_and_notches",
                stage=3,
                summary=f"{sa_res.summary}; added {len(notch_results)} notch(es)",
                data={"seam_allowance": sa_res.data, "notches": notch_results},
                state_hash=last_res.state_hash,
            )
        return last_res

    if name == "walk_and_true_edges":
        pa = _resolve_optional_panel(project, str(args["panel_a"])) or str(args["panel_a"])
        pb = _resolve_optional_panel(project, str(args["panel_b"])) or str(args["panel_b"])
        ea = resolve_edge_landmark(str(args["edge_a"]), project.named_edges(pa))
        eb = resolve_edge_landmark(str(args["edge_b"]), project.named_edges(pb))
        return cbus.execute(
            project,
            {
                "type": "walk_edges",
                "panel_a": pa,
                "edge_a": ea,
                "panel_b": pb,
                "edge_b": eb,
                "u_walk": float(args.get("u_walk", 0.5)),
                "true_mobile": bool(args.get("true_mobile", False)),
            },
        )

    if name == "manage_seams_and_trims":
        action = str(args.get("action") or "").strip().lower()
        rest = {k: v for k, v in args.items() if k != "action"}
        if action in ("add_seam", "upsert_seam", "remove_seam", "reverse_seam", "sync_notches"):
            op_map = {
                "add_seam": "add",
                "upsert_seam": "upsert",
                "remove_seam": "remove",
                "reverse_seam": "reverse",
                "sync_notches": "sync_notches",
            }
            if rest.get("panel_a"):
                rest["panel_a"] = _resolve_optional_panel(project, str(rest["panel_a"]))
            if rest.get("panel_b"):
                rest["panel_b"] = _resolve_optional_panel(project, str(rest["panel_b"]))
            return cbus.execute(project, {"type": "manage_seam", "op": op_map[action], **rest})
        if action == "arrange_panel":
            if rest.get("panel_id"):
                rest["panel_id"] = _resolve_optional_panel(project, str(rest["panel_id"]))
            return cbus.execute(project, {"type": "arrange_panel", **rest})
        if action == "add_trim":
            return cbus.execute(project, {"type": "add_trim", **rest})
        raise ValueError(f"Unsupported manage_seams_and_trims action '{action}'.")

    if name == "assign_fabric_and_zones":
        return cbus.execute(project, {"type": "assign_fabric", **args})

    if name == "simulate_drape":
        return cbus.execute(project, {"type": "simulate_drape", **args})

    if name == "inspect_fit_diagnostics":
        return cbus.execute(project, {"type": "inspect_diagnostics", **args})

    if name == "undo_or_rollback":
        action = str(args.get("action") or "undo").strip().lower()
        if action == "rollback":
            payload: dict[str, Any] = {"type": "rollback"}
            if "index" in args:
                payload["index"] = int(args["index"])
            if "state_hash" in args:
                payload["state_hash"] = str(args["state_hash"])
            return cbus.execute(project, payload)
        if action in ("undo", "redo"):
            steps = max(1, int(args.get("steps", 1)))
            res: CommandResult | None = None
            for _ in range(steps):
                res = cbus.execute(project, {"type": action})
            assert res is not None
            return res
        raise ValueError(f"Unsupported undo_or_rollback action '{action}'. Expected undo|redo|rollback.")

    if name == "grade_and_export_deliverables":
        return cbus.execute(project, {"type": "grade_and_export", **args})

    raise ValueError(f"Unhandled tool '{name}'.")


__all__ = [
    "AGENT_TOOL_SPECS",
    "AGENT_TOOL_MAP",
    "get_tool_definitions",
    "dispatch_tool_call",
]

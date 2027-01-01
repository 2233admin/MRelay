"""20 semantic Agent tools aligned 1-to-1 to MD/CLO Stages 1-7 with JSON Schema, OpenAI, and MCP adapters.

Strict DAG Layer L3 (`agent`): imports only from `catalog/`, `document/`, `ingest/`, `fabrics.py`,
sibling `agent/` modules, and stdlib.
Zero imports from `server/`, `studio/`, `harness/`, or `blocks.py`.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

from ..catalog.garments import OUTFIT_TEMPLATES
from ..catalog.measurements import DRAFTING_PROFILES, SIZE_GRADE_SCALE
from ..document.commands import (
    CommandBus,
    CommandResult,
    SUPPORTED_EDIT_PANEL_OPS,
)
from ..document.project import GarmentProject
from .image_to_pattern import VALID_MODES, reconstruct_pattern_from_image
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
    # ------------------------------------------------------------------
    # v0.4.0 Tools (15-20): Image-to-Pattern, Raw Ingest, MD Physics/Hardware, Custom Avatar & 3D Production Exports
    # ------------------------------------------------------------------
    {
        "name": "reconstruct_from_image",
        "stage": 2,
        "stage_name": STAGE_NAMES[2],
        "command_types": ["create_garment", "ingest_raw_pattern", "adjust_fit", "simulate_drape"],
        "description": (
            "Stage 2 (Image-to-Pattern): Reconstruct an editable 2D sewing pattern and optional 3D draped garment "
            "from a fashion photo / technical flat sketch (`garment_photo`) or 2D flat pattern sheet (`pattern_sheet`), "
            "with automatic mode routing (`auto`), quantitative 2D-projection Silhouette IoU refinement, and bilingual prompt fusion."
        ),
        "parameters": {
            "type": "object",
            "required": ["image_source"],
            "properties": {
                "image_source": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Local file path, data:image/...;base64 URI, or base64-encoded image string.",
                },
                "mode": {"type": "string", "enum": list(VALID_MODES), "default": "auto"},
                "prompt": {"type": "string", "default": ""},
                "size": {"type": "string", "description": "CN size code (e.g. 165/84A) or XS-XL."},
                "profile": {"type": "string", "enum": _PROFILES_LIST},
                "fabric": {"type": "string", "enum": _FABRICS_LIST},
                "refine_silhouette": {"type": "boolean", "default": True},
                "auto_drape": {"type": "boolean", "default": True},
                "max_refinement_iters": {"type": "integer", "minimum": 1, "maximum": 8, "default": 4},
                "calibration_square_cm": {"type": "number", "exclusiveMinimum": 0.0, "default": 10.0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "ingest_raw_pattern",
        "stage": 2,
        "stage_name": STAGE_NAMES[2],
        "command_types": ["ingest_raw_pattern"],
        "description": (
            "Stage 2 (Raw Pattern Ingest): Ingest messy industrial DXF, SVG, GarmentCode JSON, or 2D raster pattern "
            "sheets with automatic unit inference, contour healing (`RawHealReport`), auto-sewing, and >25.4mm mismatch alerts."
        ),
        "parameters": {
            "type": "object",
            "required": ["source"],
            "properties": {
                "source": {
                    "type": "string",
                    "minLength": 1,
                    "description": "File path, raw DXF/SVG/JSON text, data URI, or base64-encoded raster image.",
                },
                "format": {
                    "type": "string",
                    "enum": ["auto", "dxf", "svg", "garmentcode", "image", "raster"],
                    "default": "auto",
                },
                "unit_override": {"type": "string", "enum": ["mm", "cm", "m", "in", "pt", "px"]},
                "auto_sew": {"type": "boolean", "default": True},
                "rdp_eps_mm": {"type": "number", "minimum": 0.0, "maximum": 20.0, "default": 0.5},
                "px_per_mm": {"type": "number", "exclusiveMinimum": 0.0},
                "calibration_square_cm": {"type": "number", "exclusiveMinimum": 0.0, "default": 10.0},
                "fabric": {"type": "string", "enum": _FABRICS_LIST},
                "name": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "set_panel_physics_state",
        "stage": 5,
        "stage_name": STAGE_NAMES[5],
        "command_types": ["set_panel_sim_state"],
        "description": (
            "Stage 5 (MD Panel Physics State): Apply Marvelous Designer per-panel simulation state controls — "
            "freeze/unfreeze, strengthen/unstrengthen, solidify, press/iron, deactivate/activate, warp/weft shrinkage, or thickness_mm."
        ),
        "parameters": {
            "type": "object",
            "required": ["action"],
            "properties": {
                "action": {
                    "type": "string",
                    "enum": [
                        "freeze",
                        "unfreeze",
                        "strengthen",
                        "unstrengthen",
                        "solidify",
                        "press",
                        "deactivate",
                        "activate",
                        "shrinkage",
                        "thickness",
                    ],
                },
                "panel_ids": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ]
                },
                "panel_id": {"type": "string"},
                "strengthen_scale": {"type": "number", "minimum": 1.0, "maximum": 50.0},
                "solidify_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "solidify_angle_strength": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "deactivate_sewing": {"type": "boolean"},
                "shrinkage_warp": {"type": "number", "minimum": 0.5, "maximum": 1.5},
                "shrinkage_weft": {"type": "number", "minimum": 0.5, "maximum": 1.5},
                "thickness_mm": {"type": "number", "minimum": 0.1, "maximum": 20.0},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "add_garment_hardware_or_detail",
        "stage": 4,
        "stage_name": STAGE_NAMES[4],
        "command_types": [
            "manage_pin",
            "manage_tack",
            "manage_zipper",
            "manage_topstitch",
            "manage_puckering",
            "manage_seam_tape",
            "manage_steam_zone",
            "set_internal_fold",
            "layer_clone",
        ],
        "description": (
            "Stage 4 (MD Hardware & Surface Details): Add, update, or remove Marvelous Designer garment hardware "
            "and surface details — pin, tack, zipper (with open_ratio), topstitch, puckering, seam_tape, "
            "steam_zone, internal_fold angle, or layer_clone (under/over lining)."
        ),
        "parameters": {
            "type": "object",
            "required": ["kind"],
            "properties": {
                "kind": {
                    "type": "string",
                    "enum": [
                        "pin",
                        "tack",
                        "zipper",
                        "topstitch",
                        "puckering",
                        "seam_tape",
                        "steam_zone",
                        "internal_fold",
                        "layer_clone",
                    ],
                },
                "op": {
                    "type": "string",
                    "enum": ["add", "remove", "clear", "set_open", "move_group"],
                    "default": "add",
                },
                "panel_id": {"type": "string"},
                "panel_a": {"type": "string"},
                "edge_a": {"type": "string"},
                "panel_b": {"type": "string"},
                "edge_b": {"type": "string"},
                "edge_name": {"type": "string"},
                "seam_id": {"type": "string"},
                "open_ratio": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "reverse": {"type": "boolean"},
                "uv": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "uv_a": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "uv_b": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "target_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "delta_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "avatar_xyz": {"type": "array", "items": {"type": "number"}, "minItems": 3, "maxItems": 3},
                "group": {"type": "string"},
                "tack_kind": {"type": "string", "enum": ["panel_to_panel", "panel_to_avatar"]},
                "pin_id": {"type": "string"},
                "tack_id": {"type": "string"},
                "zipper_id": {"type": "string"},
                "topstitch_id": {"type": "string"},
                "puckering_id": {"type": "string"},
                "tape_id": {"type": "string"},
                "zone_id": {"type": "string"},
                "stiffness": {"type": "number", "exclusiveMinimum": 0.0},
                "rest_length_mm": {"type": "number", "minimum": 0.0},
                "tape_width_mm": {"type": "number", "exclusiveMinimum": 0.0},
                "teeth_gauge_mm": {"type": "number", "exclusiveMinimum": 0.0},
                "slider_style": {"type": "string"},
                "offset_mm": {"type": "number", "minimum": 0.0},
                "stitch_length_mm": {"type": "number", "exclusiveMinimum": 0.0},
                "rows": {"type": "integer", "minimum": 1, "maximum": 6},
                "row_spacing_mm": {"type": "number", "exclusiveMinimum": 0.0},
                "color_hex": {"type": "string"},
                "amplitude_mm": {"type": "number", "minimum": 0.0},
                "wavelength_mm": {"type": "number", "exclusiveMinimum": 0.0},
                "width_mm": {"type": "number", "exclusiveMinimum": 0.0},
                "stretch_scale": {"type": "number", "minimum": 0.5, "maximum": 1.5},
                "center_uv": {"type": "array", "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
                "radius_mm": {"type": "number", "exclusiveMinimum": 0.0},
                "shrinkage": {"type": "number", "minimum": 0.5, "maximum": 1.5},
                "hardness": {"type": "number", "minimum": 0.0, "maximum": 1.0},
                "line_name": {"type": "string"},
                "line_index": {"type": "integer", "minimum": 0},
                "fold_angle_deg": {"type": "number", "minimum": 0.0, "maximum": 360.0},
                "fold_strength": {"type": "number", "minimum": 0.0, "maximum": 100.0},
                "direction": {"type": "string", "enum": ["under", "over"]},
                "new_panel_id": {"type": "string"},
                "sew_perimeter": {"type": "boolean"},
            },
            "additionalProperties": True,
        },
    },
    {
        "name": "import_custom_avatar",
        "stage": 1,
        "stage_name": STAGE_NAMES[1],
        "command_types": ["import_avatar_obj", "simulate_drape"],
        "description": (
            "Stage 1 (Custom Avatar): Import a custom 3D human mannequin mesh from Wavefront OBJ text or file path "
            "with automatic bounding-volume (BV) fitting and optional immediate 3D re-drape."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "obj_text": {"type": "string", "description": "Raw Wavefront OBJ content or path to an .obj file."},
                "obj_path": {"type": "string", "description": "Filesystem path to a custom .obj avatar mesh."},
                "auto_fit_bv": {"type": "boolean", "default": True},
                "auto_drape": {"type": "boolean", "default": False},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "export_3d_production_asset",
        "stage": 7,
        "stage_name": STAGE_NAMES[7],
        "command_types": ["pack_uvs", "export_3d_asset"],
        "description": (
            "Stage 7 (3D Production Export): Pack normalized [0, 1] UVs and export 3D production assets "
            "in OpenUSD (`usda`), Thick Manifold OBJ (`obj_thick`), Thin OBJ (`obj_thin`), or 2D UV Layout SVG (`uv_svg`)."
        ),
        "parameters": {
            "type": "object",
            "required": ["format"],
            "properties": {
                "format": {"type": "string", "enum": ["usda", "obj_thick", "obj_thin", "uv_svg"]},
                "pack_uvs": {"type": "boolean", "default": True},
                "margin": {"type": "number", "minimum": 0.0, "maximum": 0.4},
                "include_strain_colors": {"type": "boolean", "default": False},
                "thickness_mm": {"type": "number", "minimum": 0.1, "maximum": 20.0},
                "thick": {"type": "boolean"},
                "output_path": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
)

AGENT_TOOL_MAP: dict[str, dict[str, Any]] = {spec["name"]: spec for spec in AGENT_TOOL_SPECS}


def get_tool_definitions(format: str = "json_schema") -> list[dict[str, Any]]:
    """Export all 20 semantic Agent tool schemas in `json_schema`, `openai`, or `mcp` format."""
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

    if name == "reconstruct_from_image":
        image_source = args.get("image_source")
        if image_source is None:
            raise ValueError("reconstruct_from_image requires 'image_source'.")
        res_img = reconstruct_pattern_from_image(
            image_source,
            mode=str(args.get("mode", "auto")),
            prompt=str(args.get("prompt", "")),
            size=args.get("size"),
            profile=args.get("profile"),
            fabric=args.get("fabric"),
            auto_drape=bool(args.get("auto_drape", True)),
            refine_silhouette=bool(args.get("refine_silhouette", True)),
            max_refinement_iters=int(args.get("max_refinement_iters", 4)),
            calibration_square_cm=float(args.get("calibration_square_cm", 10.0)),
            vision_analyzer=args.get("vision_analyzer"),
            target_project=project,
            bus=cbus,
        )
        cat = res_img.visual_features.garment_category if res_img.visual_features else "pattern_sheet"
        iou_str = f", refined_iou={res_img.refined_iou:.3f}" if res_img.refined_iou is not None else ""
        return CommandResult(
            ok=res_img.ok,
            command="reconstruct_from_image",
            stage=2,
            summary=f"Reconstructed {cat} via mode='{res_img.detected_mode}' ({len(project.panel_ids())} panels{iou_str})",
            data=res_img.to_dict(include_spec=False),
            state_hash=project.state_hash(),
        )

    if name == "ingest_raw_pattern":
        payload = {"type": "ingest_raw_pattern", **args}
        if str(payload.get("format", "")).strip().lower() == "raster":
            payload["format"] = "image"
        return cbus.execute(project, payload)

    if name == "set_panel_physics_state":
        payload = {"type": "set_panel_sim_state", **args}
        if "panel_id" in payload and payload["panel_id"] is not None:
            payload["panel_id"] = _resolve_optional_panel(project, str(payload["panel_id"]))
        if "panel_ids" in payload and payload["panel_ids"] is not None:
            pids = payload["panel_ids"]
            if isinstance(pids, str) and pids != "*":
                payload["panel_ids"] = [_resolve_optional_panel(project, pids)]
            elif isinstance(pids, list):
                payload["panel_ids"] = [_resolve_optional_panel(project, str(p)) for p in pids]
        return cbus.execute(project, payload)

    if name == "add_garment_hardware_or_detail":
        kind = str(args.get("kind") or "").strip().lower()
        rest = {k: v for k, v in args.items() if k != "kind"}
        if rest.get("panel_id"):
            rest["panel_id"] = _resolve_optional_panel(project, str(rest["panel_id"]))
        if rest.get("panel_a"):
            rest["panel_a"] = _resolve_optional_panel(project, str(rest["panel_a"]))
        if rest.get("panel_b"):
            rest["panel_b"] = _resolve_optional_panel(project, str(rest["panel_b"]))

        if kind == "pin":
            return cbus.execute(project, {"type": "manage_pin", "op": rest.pop("op", "add"), **rest})

        if kind == "tack":
            tack_kind = rest.pop("tack_kind", "panel_to_panel")
            return cbus.execute(project, {"type": "manage_tack", "op": rest.pop("op", "add"), "kind": tack_kind, **rest})

        if kind == "zipper":
            if rest.get("panel_a") and rest.get("edge_a"):
                rest["edge_a"] = resolve_edge_landmark(str(rest["edge_a"]), project.named_edges(str(rest["panel_a"])))
            if rest.get("panel_b") and rest.get("edge_b"):
                rest["edge_b"] = resolve_edge_landmark(str(rest["edge_b"]), project.named_edges(str(rest["panel_b"])))
            return cbus.execute(project, {"type": "manage_zipper", "op": rest.pop("op", "add"), **rest})

        if kind == "topstitch":
            if rest.get("panel_id") and rest.get("edge_name"):
                rest["edge_name"] = resolve_edge_landmark(str(rest["edge_name"]), project.named_edges(str(rest["panel_id"])))
            return cbus.execute(project, {"type": "manage_topstitch", "op": rest.pop("op", "add"), **rest})

        if kind == "puckering":
            if not rest.get("seam_id") and project.spec.get("seams"):
                rest["seam_id"] = str(project.spec["seams"][0]["id"])
            return cbus.execute(project, {"type": "manage_puckering", "op": rest.pop("op", "add"), **rest})

        if kind == "seam_tape":
            if rest.get("panel_id") and rest.get("edge_name"):
                rest["edge_name"] = resolve_edge_landmark(str(rest["edge_name"]), project.named_edges(str(rest["panel_id"])))
            return cbus.execute(project, {"type": "manage_seam_tape", "op": rest.pop("op", "add"), **rest})

        if kind == "steam_zone":
            return cbus.execute(project, {"type": "manage_steam_zone", "op": rest.pop("op", "add"), **rest})

        if kind == "internal_fold":
            rest.pop("op", None)
            pid = str(rest.get("panel_id") or project.panel_ids()[0])
            rest["panel_id"] = pid
            panel_obj = project.get_panel(pid)
            if not panel_obj.get("internal_lines"):
                loop = panel_obj.get("outer_loop") or []
                xs = [float(pt[0]) for pt in loop] or [-0.15, 0.15]
                ys = [float(pt[1]) for pt in loop] or [0.0, 0.4]
                cx = round(0.5 * (min(xs) + max(xs)), 5)
                y0 = round(min(ys) + 0.15 * (max(ys) - min(ys)), 5)
                y1 = round(min(ys) + 0.85 * (max(ys) - min(ys)), 5)
                lname = str(rest.get("line_name") or f"{pid}_fold_1")
                cbus.execute(
                    project,
                    {
                        "type": "edit_panel",
                        "panel_id": pid,
                        "op": "add_internal_line",
                        "args": {
                            "id": lname,
                            "points_2d": [[cx, y0], [cx, y1]],
                            "fold_angle_deg": float(rest.get("fold_angle_deg", 150.0)),
                            "fold_strength": float(rest.get("fold_strength", 20.0)),
                        },
                    },
                )
                rest["line_name"] = lname
                rest.pop("line_index", None)
            elif "line_name" not in rest and "line_index" not in rest:
                rest["line_index"] = 0
            return cbus.execute(project, {"type": "set_internal_fold", **rest})

        if kind == "layer_clone":
            rest.pop("op", None)
            pid = str(rest.get("panel_id") or project.panel_ids()[0])
            rest["panel_id"] = pid
            direction = str(rest.get("direction") or "under").strip().lower()
            rest["direction"] = direction
            req_id = str(rest.pop("new_panel_id", "") or rest.pop("new_id", "") or "").strip()
            if not req_id:
                existing = set(project.panel_ids())
                base = f"{pid}_{direction}_clone"
                cand = base
                idx = 1
                while cand in existing:
                    idx += 1
                    cand = f"{base}_{idx}"
                req_id = cand
            rest["new_panel_id"] = req_id
            return cbus.execute(project, {"type": "layer_clone", **rest})

        raise ValueError(
            f"Unsupported add_garment_hardware_or_detail kind '{kind}'. Expected one of "
            "pin|tack|zipper|topstitch|puckering|seam_tape|steam_zone|internal_fold|layer_clone."
        )

    if name == "import_custom_avatar":
        obj_text = args.get("obj_text")
        obj_path = args.get("obj_path")
        if obj_path:
            obj_text = Path(str(obj_path)).read_text(encoding="utf-8")
        elif isinstance(obj_text, str) and len(obj_text) < 512 and "\n" not in obj_text:
            p = Path(obj_text)
            if p.exists() and p.is_file():
                obj_text = p.read_text(encoding="utf-8")
        if not obj_text or not str(obj_text).strip():
            raise ValueError("import_custom_avatar requires 'obj_text' or 'obj_path'.")
        imp_res = cbus.execute(
            project,
            {
                "type": "import_avatar_obj",
                "obj_text": str(obj_text),
                "auto_fit_bv": bool(args.get("auto_fit_bv", True)),
            },
        )
        if bool(args.get("auto_drape", False)):
            drape_res = cbus.execute(project, {"type": "simulate_drape", "steps": 8, "substeps": 4})
            combined = dict(imp_res.data)
            combined["drape"] = drape_res.data
            return CommandResult(
                ok=bool(imp_res.ok and drape_res.ok),
                command="import_custom_avatar",
                stage=1,
                summary=f"{imp_res.summary}; {drape_res.summary}",
                data=combined,
                state_hash=drape_res.state_hash,
            )
        return imp_res

    if name == "export_3d_production_asset":
        do_pack = bool(args.get("pack_uvs", True))
        uv_data: dict[str, Any] | None = None
        if do_pack:
            pack_cmd: dict[str, Any] = {"type": "pack_uvs"}
            if args.get("margin") is not None:
                pack_cmd["margin"] = float(args["margin"])
            uv_res = cbus.execute(project, pack_cmd)
            uv_data = uv_res.data

        exp_cmd: dict[str, Any] = {
            "type": "export_3d_asset",
            "format": str(args["format"]),
        }
        for k in ("include_strain_colors", "thickness_mm", "margin", "thick", "output_path"):
            if k in args and args[k] is not None:
                exp_cmd[k] = args[k]
        exp_res = cbus.execute(project, exp_cmd)
        if uv_data is not None:
            combined = dict(exp_res.data)
            combined["uv_pack"] = uv_data
            return CommandResult(
                ok=exp_res.ok,
                command="export_3d_production_asset",
                stage=7,
                summary=f"Packed UVs + {exp_res.summary}",
                data=combined,
                state_hash=exp_res.state_hash,
            )
        return exp_res

    raise ValueError(f"Unhandled tool '{name}'.")


class AgentToolRegistry:
    """Typed registry wrapping all 20 semantic Agent tools with schema export & dispatch."""

    def __init__(self, specs: tuple[dict[str, Any], ...] = AGENT_TOOL_SPECS) -> None:
        self._specs: tuple[dict[str, Any], ...] = tuple(specs)
        self._by_name: dict[str, dict[str, Any]] = {s["name"]: s for s in self._specs}

    @property
    def specs(self) -> tuple[dict[str, Any], ...]:
        return self._specs

    def __len__(self) -> int:
        return len(self._specs)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and name in self._by_name

    def names(self) -> list[str]:
        return [s["name"] for s in self._specs]

    def get(self, name: str) -> dict[str, Any]:
        if name not in self._by_name:
            raise KeyError(f"Unknown agent tool '{name}'.")
        return copy.deepcopy(self._by_name[name])

    def definitions(self, format: str = "json_schema") -> list[dict[str, Any]]:
        return get_tool_definitions(format=format)

    def dispatch(
        self,
        project: GarmentProject,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        bus: CommandBus | None = None,
    ) -> CommandResult:
        return dispatch_tool_call(project, tool_name, arguments, bus=bus)


__all__ = [
    "AGENT_TOOL_SPECS",
    "AGENT_TOOL_MAP",
    "AgentToolRegistry",
    "get_tool_definitions",
    "dispatch_tool_call",
]

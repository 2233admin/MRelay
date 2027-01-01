"""Unified 7-stage CommandBus executing all 16 canonical MD/CLO garment workflow commands over Rust FFI.

Strict DAG Layer L2 (`document`): imports only from `native`, `fabrics`, `catalog/`, and sibling `document/` modules.
Zero imports from `harness/`, `agent/`, `server/`, or `studio/`.
"""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..catalog.garments import (
    add_pleat_lines,
    build_template_garment,
    draft_collar,
    draft_kimono_sleeve,
    draft_pleated_skirt_panel,
    draft_raglan_sleeve,
    draft_two_piece_jacket_sleeve,
    grade_garment,
)
from ..catalog.measurements import (
    BodyMeasurements,
    SIZE_GRADE_SCALE,
    resolve_measurements,
)
from ..catalog.wearability import wearability_gate
from ..fabrics import FabricLibrary
from ..native import (
    add_edge_dart,
    add_internal_dart_native,
    add_notch,
    auto_infer_seams,
    check_sewing_lengths,
    compute_cut_loop,
    convert_line_to_hole,
    create_solver_session,
    cut_and_sew,
    cut_by_polyline,
    export_rul,
    grade_pointwise,
    heal_dxf,
    import_rul,
    inspect_mesh_quality,
    layer_clone_panel,
    merge_panels,
    pattern_op,
    promote_to_brep,
    propagate_symmetry,
    remap_topology_after_edit,
    rotate_dart,
    run_pipeline,
    set_edge_seam_allowance,
    slash_and_spread,
    sync_seam_anchors_from_notches,
    tessellate_brep,
    topstitch_polylines,
    trace_internal_shape,
    unfold_panel,
    walk_pattern,
)
from .export_3d import (
    export_obj_thick,
    export_obj_thin,
    export_openusd_usda,
    export_uv_svg,
    pack_project_uvs,
)
from .project import GarmentProject, parse_obj_mesh

# Full 43-op parity set for `edit_panel`
SUPPORTED_EDIT_PANEL_OPS: frozenset[str] = frozenset(
    {
        "scale_ease",
        "set_particle_distance",
        "set_mesh_mode",
        "set_layer",
        "add_local_zone",
        "add_internal_dart",
        "add_internal_line",
        "add_pleats",
        "add_local_refinement",
        "translate_loop",
        "cut_and_sew",
        "cut_by_polyline",
        "merge_panels",
        "unfold",
        "symmetric_clone",
        "add_edge_dart",
        "rotate_dart",
        "slash_and_spread",
        "walk_edge",
        "walk_pattern",
        "true_edge",
        "round_corner",
        "offset_internal_line",
        "add_seam_allowance",
        "set_edge_seam_allowance",
        "promote_to_brep",
        "tessellate_brep",
        "compute_cut_loop",
        "add_symmetry_link",
        "propagate_symmetry",
        "trace_internal_shape",
        "convert_line_to_hole",
        "add_notch",
        "grade_panel",
        "grade_pointwise",
        "export_aama_dxf",
        "import_aama_dxf",
        "export_rul",
        "import_rul",
        "flatten_3d_patch",
        "extract_obj_uv",
        "draft_set_in_sleeve",
        "draft_patch_pocket",
    }
)

SUPPORTED_COMMAND_TYPES: tuple[str, ...] = (
    "set_avatar",
    "create_garment",
    "import_pattern",
    "adjust_fit",
    "edit_panel",
    "add_component",
    "set_seam_allowance",
    "add_notch",
    "walk_edges",
    "manage_seam",
    "arrange_panel",
    "assign_fabric",
    "simulate_drape",
    "inspect_diagnostics",
    "grade_and_export",
    "undo",
    "redo",
    "rollback",
    "add_trim",
    # v0.4.0 MD Core, Ingestion, Custom Avatar, UV Pack & 3D Export
    "ingest_raw_pattern",
    "import_avatar_obj",
    "set_panel_sim_state",
    "manage_pin",
    "manage_tack",
    "manage_zipper",
    "manage_topstitch",
    "manage_puckering",
    "manage_seam_tape",
    "manage_steam_zone",
    "set_internal_fold",
    "layer_clone",
    "auto_sew",
    "pack_uvs",
    "export_3d_asset",
)


@dataclass
class CommandResult:
    """Structured result emitted by `CommandBus.execute`."""

    ok: bool
    command: str
    stage: int
    summary: str
    data: dict[str, Any] = field(default_factory=dict)
    state_hash: str = ""
    remap_report: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "command": self.command,
            "stage": self.stage,
            "summary": self.summary,
            "data": copy.deepcopy(self.data),
            "state_hash": self.state_hash,
            "remap_report": copy.deepcopy(self.remap_report),
        }


def _read_text_or_path(content_or_path: str) -> str:
    s = str(content_or_path)
    if "\n" not in s and len(s) < 512:
        p = Path(s)
        if p.exists() and p.is_file():
            return p.read_text(encoding="utf-8")
    return s


def _sync_project_avatar_from_spec(project: GarmentProject) -> None:
    if project.spec.get("profile"):
        project.profile = str(project.spec["profile"])
    av = project.spec.get("avatar")
    if isinstance(av, dict) and isinstance(av.get("measurements"), dict):
        project.body = BodyMeasurements.from_dict(av["measurements"])
    if isinstance(av, dict) and av.get("custom_avatar_loaded"):
        stash = getattr(project, "_avatar_obj_stash", None)
        if isinstance(stash, dict):
            key = str(av.get("custom_avatar_sha") or "")
            if key and key in stash:
                project.avatar_obj_text = stash[key]
    elif isinstance(av, dict) and not av.get("custom_avatar_loaded"):
        if hasattr(project, "_avatar_obj_stash"):
            project.avatar_obj_text = None


def _auto_remap_topology(
    project: GarmentProject,
    remap_report: dict[str, Any] | None,
) -> dict[str, Any] | None:
    if not remap_report:
        return None
    spec = project.spec
    seams = spec.get("seams") or []
    elastics = spec.get("elastics") or []
    trims = spec.get("trims") or []
    if not seams and not elastics and not trims:
        return {
            "seams_updated": 0,
            "seams_split": 0,
            "seams_removed": 0,
            "elastics_updated": 0,
            "trims_updated": 0,
            "warnings": [],
        }
    remapped = remap_topology_after_edit(seams, elastics, trims, remap_report)
    spec["seams"] = remapped["seams"]
    spec["elastics"] = remapped["elastics"]
    if "trims" in spec or remapped["trims"]:
        spec["trims"] = remapped["trims"]
    return remapped["stats"]


def _normalize_seams_for_rust(seams: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for seam in seams:
        if not isinstance(seam, dict):
            continue
        slt = seam.get("seam_line_type")
        if isinstance(slt, str) and slt != slt.lower():
            copied = dict(seam)
            copied["seam_line_type"] = slt.lower()
            out.append(copied)
        else:
            out.append(seam)
    return out


def _build_rust_pipeline_request(
    project: GarmentProject,
    avatar_verts: list[list[float]],
    avatar_tris: list[list[int]],
    pinned_vertices: list[int] | None = None,
) -> dict[str, Any]:
    spec = project.spec
    solver_cfg = dict(spec.get("solver") or {})
    frames = int(solver_cfg.pop("frames", 10))
    two_stage_weld = bool(solver_cfg.pop("two_stage_weld", True))
    av_spec = spec.get("avatar")
    avatar_payload: dict[str, Any] | None = None
    if isinstance(av_spec, dict) and (
        project.avatar_obj_text or av_spec.get("auto_fit_bv_from_mesh")
    ):
        avatar_payload = {
            "name": str(av_spec.get("name") or av_spec.get("profile") or project.profile),
            "custom_mesh_verts": list(av_spec.get("custom_mesh_verts") or []),
            "custom_mesh_tris": list(av_spec.get("custom_mesh_tris") or []),
            "auto_fit_bv_from_mesh": bool(av_spec.get("auto_fit_bv_from_mesh", False)),
        }
    req: dict[str, Any] = {
        "fabrics": spec.get("fabrics") or {},
        "panels": spec["panels"],
        "seams": _normalize_seams_for_rust(spec.get("seams") or []),
        "elastics": spec.get("elastics") or [],
        "trims": spec.get("trims") or [],
        "pressure_zones": spec.get("pressure_zones") or [],
        "pins": spec.get("pins") or [],
        "tacks": spec.get("tacks") or [],
        "zippers": spec.get("zippers") or [],
        "topstitches": spec.get("topstitches") or [],
        "puckerings": spec.get("puckerings") or [],
        "seam_tapes": spec.get("seam_tapes") or [],
        "steam_zones": spec.get("steam_zones") or [],
        "avatar_verts": avatar_verts,
        "avatar_tris": avatar_tris,
        "pinned_vertices": list(pinned_vertices) if pinned_vertices is not None else [],
        "frames": frames,
        "two_stage_weld": two_stage_weld,
        "solver_params": solver_cfg if solver_cfg else None,
        "solver_v3": spec.get("solver_v3"),
    }
    if avatar_payload is not None:
        req["avatar"] = avatar_payload
    if project.avatar_obj_text is not None:
        req["avatar_obj_text"] = project.avatar_obj_text
    return req


def _compute_strain_per_vertex(rust_result: dict[str, Any]) -> list[float]:
    pos3d = np.asarray(rust_result.get("positions_3d") or [], dtype=np.float32)
    tris = np.asarray(rust_result.get("triangles") or [], dtype=np.int32)
    n_verts = int(pos3d.shape[0])
    if n_verts == 0 or tris.shape[0] == 0:
        return [0.0] * n_verts

    uv_all = np.zeros((n_verts, 2), dtype=np.float32)
    offsets = rust_result.get("panel_vertex_offsets") or {}
    for pm in rust_result.get("panel_meshes") or []:
        off = int(offsets.get(pm["panel_id"], 0))
        p_uv = np.asarray(pm["uv"], dtype=np.float32)
        end = min(n_verts, off + p_uv.shape[0])
        uv_all[off:end] = p_uv[: end - off]

    i0, i1, i2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e3_01 = np.linalg.norm(pos3d[i1] - pos3d[i0], axis=1)
    e3_12 = np.linalg.norm(pos3d[i2] - pos3d[i1], axis=1)
    e3_20 = np.linalg.norm(pos3d[i0] - pos3d[i2], axis=1)
    e2_01 = np.maximum(np.linalg.norm(uv_all[i1] - uv_all[i0], axis=1), 1e-5)
    e2_12 = np.maximum(np.linalg.norm(uv_all[i2] - uv_all[i1], axis=1), 1e-5)
    e2_20 = np.maximum(np.linalg.norm(uv_all[i0] - uv_all[i2], axis=1), 1e-5)

    tri_strain = ((e3_01 / e2_01 + e3_12 / e2_12 + e3_20 / e2_20) / 3.0 - 1.0) * 100.0
    tri_strain = np.clip(tri_strain, -30.0, 60.0)

    accum = np.zeros(n_verts, dtype=np.float64)
    counts = np.zeros(n_verts, dtype=np.float64)
    np.add.at(accum, i0, tri_strain)
    np.add.at(accum, i1, tri_strain)
    np.add.at(accum, i2, tri_strain)
    np.add.at(counts, i0, 1.0)
    np.add.at(counts, i1, 1.0)
    np.add.at(counts, i2, 1.0)
    vert_strain = np.divide(accum, np.maximum(counts, 1.0))
    return [round(float(x), 3) for x in vert_strain]


def _write_obj_from_mesh(
    out_path: Path,
    vertices: list[list[float]],
    triangles: list[list[int]],
    panel_meshes: list[dict[str, Any]],
    panel_vertex_offsets: dict[str, int],
) -> int:
    lines: list[str] = ["# MRelay Garment Core v0.3.5 Wavefront OBJ Export"]
    for v in vertices:
        lines.append(f"v {float(v[0]):.6f} {float(v[1]):.6f} {float(v[2]):.6f}")

    n_verts = len(vertices)
    uv_all: list[list[float]] = [[0.0, 0.0] for _ in range(n_verts)]
    for pm in panel_meshes:
        off = int(panel_vertex_offsets.get(pm["panel_id"], 0))
        for local_i, uv in enumerate(pm.get("uv") or []):
            if off + local_i < n_verts:
                uv_all[off + local_i] = [float(uv[0]), float(uv[1])]
    for uv in uv_all:
        lines.append(f"vt {uv[0]:.6f} {uv[1]:.6f}")

    if panel_meshes:
        for pm in panel_meshes:
            pid = str(pm["panel_id"])
            off = int(panel_vertex_offsets.get(pid, 0))
            lines.append(f"g {pid}")
            for tri in pm.get("triangles") or []:
                a, b, c = off + int(tri[0]) + 1, off + int(tri[1]) + 1, off + int(tri[2]) + 1
                lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")
    else:
        lines.append("g garment")
        for tri in triangles:
            a, b, c = int(tri[0]) + 1, int(tri[1]) + 1, int(tri[2]) + 1
            lines.append(f"f {a}/{a} {b}/{b} {c}/{c}")

    text = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8"))


def _synthesize_default_grade_rules(panel: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate clean pointwise grading rules from panel vertex geometry when no explicit rules exist."""
    pts = panel.get("outer_loop") or []
    if not pts:
        return []
    xs = [float(p[0]) for p in pts]
    ys = [float(p[1]) for p in pts]
    cx = 0.5 * (min(xs) + max(xs))
    y_min = min(ys)
    dx_scale = (SIZE_GRADE_SCALE["L"]["circumference"] - 1.0) * 1000.0
    dy_scale = (SIZE_GRADE_SCALE["L"]["length"] - 1.0) * 1000.0
    rules: list[dict[str, Any]] = []
    for idx, pt in enumerate(pts):
        rules.append(
            {
                "anchor_or_vertex": str(idx),
                "dx_mm_per_size": round((float(pt[0]) - cx) * dx_scale, 3),
                "dy_mm_per_size": round((float(pt[1]) - y_min) * dy_scale, 3),
            }
        )
    return rules


def _resolve_target_panels(
    project: GarmentProject,
    panel_ids: list[str] | str | None = None,
    panel_id: str | None = None,
) -> list[dict[str, Any]]:
    if panel_ids is None and panel_id is None:
        return list(project.spec.get("panels", []))
    if panel_ids == "*" or panel_id == "*":
        return list(project.spec.get("panels", []))
    ids: list[str] = []
    if isinstance(panel_ids, str):
        ids.append(panel_ids)
    elif isinstance(panel_ids, (list, tuple)):
        ids.extend(str(x) for x in panel_ids)
    if panel_id is not None and panel_id not in ids:
        ids.append(str(panel_id))
    return [project.get_panel(pid) for pid in ids]


class CommandBus:
    """Single deterministic execution entry point for all 7-stage MD/CLO garment workflow commands."""

    def __init__(self) -> None:
        self._fabrics: FabricLibrary | None = None

    @property
    def fabrics(self) -> FabricLibrary:
        if self._fabrics is None:
            self._fabrics = FabricLibrary()
        return self._fabrics

    @classmethod
    def supported_commands(cls) -> tuple[str, ...]:
        """Return all registered canonical CommandBus command names."""
        return SUPPORTED_COMMAND_TYPES

    def execute(self, project: GarmentProject, command: dict[str, Any]) -> CommandResult:
        """Validate and execute one workflow command on `project`, updating history on mutations."""
        if not isinstance(command, dict):
            raise ValueError("command must be a dict.")
        cmd_type = str(command.get("type") or command.get("command") or "").strip().lower()
        if not cmd_type:
            raise ValueError("command requires a non-empty 'type' field.")

        nested = command.get("params")
        params: dict[str, Any] = {}
        if isinstance(nested, dict):
            params.update(nested)
        for k, v in command.items():
            if k not in ("type", "command", "params"):
                params[k] = v

        dispatch = {
            "set_avatar": self._cmd_set_avatar,
            "create_garment": self._cmd_create_garment,
            "import_pattern": self._cmd_import_pattern,
            "adjust_fit": self._cmd_adjust_fit,
            "edit_panel": self._cmd_edit_panel,
            "add_component": self._cmd_add_component,
            "set_seam_allowance": self._cmd_set_seam_allowance,
            "add_notch": self._cmd_add_notch,
            "walk_edges": self._cmd_walk_edges,
            "manage_seam": self._cmd_manage_seam,
            "arrange_panel": self._cmd_arrange_panel,
            "add_trim": self._cmd_add_trim,
            "assign_fabric": self._cmd_assign_fabric,
            "simulate_drape": self._cmd_simulate_drape,
            "inspect_diagnostics": self._cmd_inspect_diagnostics,
            "grade_and_export": self._cmd_grade_and_export,
            "undo": self._cmd_undo,
            "redo": self._cmd_redo,
            "rollback": self._cmd_rollback,
            # v0.4.0 MD Core, Raw Ingestion, Avatar OBJ, UV Packing & 3D Export
            "ingest_raw_pattern": self._cmd_ingest_raw_pattern,
            "import_avatar_obj": self._cmd_import_avatar_obj,
            "set_panel_sim_state": self._cmd_set_panel_sim_state,
            "manage_pin": self._cmd_manage_pin,
            "manage_tack": self._cmd_manage_tack,
            "manage_zipper": self._cmd_manage_zipper,
            "manage_topstitch": self._cmd_manage_topstitch,
            "manage_puckering": self._cmd_manage_puckering,
            "manage_seam_tape": self._cmd_manage_seam_tape,
            "manage_steam_zone": self._cmd_manage_steam_zone,
            "set_internal_fold": self._cmd_set_internal_fold,
            "layer_clone": self._cmd_layer_clone,
            "auto_sew": self._cmd_auto_sew,
            "pack_uvs": self._cmd_pack_uvs,
            "export_3d_asset": self._cmd_export_3d_asset,
        }
        handler = dispatch.get(cmd_type)
        if handler is None:
            raise ValueError(
                f"Unsupported command type '{cmd_type}'. Supported: {list(SUPPORTED_COMMAND_TYPES)}"
            )
        return handler(project, params)

    # ------------------------------------------------------------------
    # Stage 1: Avatar & Size
    # ------------------------------------------------------------------
    def _cmd_set_avatar(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        profile = str(params.get("profile") or project.profile)
        size = params.get("size") or params.get("size_code")
        overrides = params.get("measurements") or params.get("overrides")
        body = resolve_measurements(size_code=size, profile=profile, overrides=overrides)

        project.profile = profile
        project.body = body
        project.spec["profile"] = profile
        if size is not None:
            project.spec["size"] = str(size)
        project.spec["avatar"] = {
            "profile": profile,
            "size": str(size or project.spec.get("size", "M")),
            "measurements": body.to_dict(),
        }
        project.last_drape = None
        project.active_stage = 1

        label = f"Set avatar ({profile}, size={project.spec['avatar']['size']})"
        entry = project.history.push(project.spec, label=label, command_kind="set_avatar")
        return CommandResult(
            ok=True,
            command="set_avatar",
            stage=1,
            summary=label,
            data={
                "profile": profile,
                "size": project.spec["avatar"]["size"],
                "measurements": body.to_dict(),
            },
            state_hash=entry.state_hash,
        )

    # ------------------------------------------------------------------
    # Stage 2: 2D Block / Import
    # ------------------------------------------------------------------
    def _cmd_create_garment(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        template = str(params.get("template") or "bodice_shirt")
        profile = str(params.get("profile") or project.profile)
        size = str(params.get("size") or params.get("size_code") or "M")
        fabric = params.get("fabric")
        overrides = params.get("measurements") or params.get("overrides")
        pd_mm = float(params.get("particle_distance_mm", 35.0))

        body = resolve_measurements(size_code=size, profile=profile, overrides=overrides)
        spec = build_template_garment(
            template=template,
            body=body,
            profile=profile,
            fabric=str(fabric) if fabric is not None else None,
            size=size,
            particle_distance_mm=pd_mm,
        )

        project.profile = profile
        project.body = body
        project.spec = spec
        project.last_drape = None
        project.active_stage = 2
        project.metadata["template"] = template
        project.metadata["size"] = size

        label = f"Create garment '{template}' ({profile}, {size})"
        entry = project.history.push(
            project.spec,
            label=label,
            command_kind="create_garment",
            summary={"template": template, "panel_count": len(spec["panels"]), "seam_count": len(spec["seams"])},
        )
        return CommandResult(
            ok=True,
            command="create_garment",
            stage=2,
            summary=label,
            data={
                "template": template,
                "profile": profile,
                "size": size,
                "panel_ids": project.panel_ids(),
                "seam_count": len(spec["seams"]),
                "wearability": wearability_gate(spec, body=body, profile=profile),
            },
            state_hash=entry.state_hash,
        )

    def _cmd_import_pattern(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        fmt = str(params.get("format") or "").strip().lower().lstrip(".")
        if fmt not in {"dxf", "rul", "obj"}:
            raise ValueError(f"Unsupported import_pattern format '{fmt}'. Expected dxf|rul|obj.")

        raw_src = (
            params.get("content_or_path")
            or params.get("input_path")
            or params.get(f"{fmt}_text")
            or params.get("content")
        )
        if not raw_src:
            raise ValueError("import_pattern requires 'content_or_path' (or input_path / content).")
        text = _read_text_or_path(str(raw_src))
        panel_id = str(params.get("panel_id", "*"))
        fabric = str(params.get("fabric", "cotton_poplin"))
        pd_mm = float(params.get("pd_mm", 25.0))

        data: dict[str, Any]
        if fmt == "dxf":
            res = pattern_op({"op": "import_aama_dxf", "dxf_text": text, "fabric": fabric, "pd_mm": pd_mm})
            imported = res.get("panels") or []
            project.spec.setdefault("panels", []).extend(imported)
            data = {"format": "dxf", "imported_ids": [p["id"] for p in imported], "count": len(imported)}
        elif fmt == "rul":
            table = import_rul(text)
            rules = list(table.get("rules") or [])
            if panel_id != "*":
                target = project.get_panel(panel_id)
                target["grading_rules"] = rules
                applied = [panel_id]
            else:
                applied = []
                for p in project.spec.get("panels", []):
                    p["grading_rules"] = copy.deepcopy(rules)
                    applied.append(p["id"])
            data = {
                "format": "rul",
                "base_size": table.get("base_size"),
                "sizes": table.get("sizes"),
                "rule_count": len(rules),
                "applied_panels": applied,
            }
        else:
            uv_scale_m = float(params.get("uv_scale_m", 1.0))
            res = pattern_op(
                {
                    "op": "extract_obj_uv",
                    "obj_text": text,
                    "uv_scale_m": uv_scale_m,
                    "fabric": fabric,
                    "pd_mm": pd_mm,
                }
            )
            extracted = res.get("panels") or []
            project.spec.setdefault("panels", []).extend(extracted)
            data = {"format": "obj", "extracted_ids": [p["id"] for p in extracted], "count": len(extracted)}

        project.last_drape = None
        project.active_stage = 2
        label = f"Import {fmt.upper()} pattern ({data.get('count', data.get('rule_count', 0))} items)"
        entry = project.history.push(project.spec, label=label, command_kind="import_pattern", summary=data)
        return CommandResult(
            ok=True,
            command="import_pattern",
            stage=2,
            summary=label,
            data=data,
            state_hash=entry.state_hash,
        )

    # ------------------------------------------------------------------
    # Stage 3: 2D Pattern Styling
    # ------------------------------------------------------------------
    def _cmd_adjust_fit(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        waist_cm = float(params.get("waist_delta_cm", 0.0) or 0.0)
        bust_cm = float(params.get("bust_delta_cm", 0.0) or 0.0)
        hip_cm = float(params.get("hip_delta_cm", 0.0) or 0.0)
        length_cm = float(params.get("length_delta_cm", 0.0) or 0.0)
        sleeve_cm = float(params.get("sleeve_delta_cm", 0.0) or 0.0)
        scale_u = float(params.get("scale_u", 1.0) or 1.0)
        scale_v = float(params.get("scale_v", 1.0) or 1.0)

        if scale_u <= 0.0 or scale_v <= 0.0:
            raise ValueError("scale_u and scale_v must be positive.")

        explicit_targets = params.get("panel_ids") is not None or params.get("panel_id") is not None
        targets = _resolve_target_panels(project, params.get("panel_ids"), params.get("panel_id"))
        if not targets:
            raise ValueError("No panels available to adjust.")

        changes: list[dict[str, Any]] = []

        for panel in targets:
            pid = str(panel["id"]).lower()
            is_sleeve = "sleeve" in pid
            is_skirt = "skirt" in pid or "peplum" in pid
            is_trouser = "trouser" in pid or "pant" in pid
            is_collar = "collar" in pid or "pocket" in pid
            is_bodice = (not is_sleeve and not is_skirt and not is_trouser and not is_collar)

            # Skip unrelated panels when user did not explicitly target them
            if not explicit_targets and is_collar and scale_u == 1.0 and scale_v == 1.0:
                continue

            pts = panel["outer_loop"]
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            width = max(x_max - x_min, 1e-4)
            height = max(y_max - y_min, 1e-4)
            cx = 0.5 * (x_min + x_max)

            # Length scale
            sy = scale_v
            if is_sleeve and sleeve_cm != 0.0:
                sy *= max(0.3, (height + sleeve_cm / 100.0) / height)
            elif (not is_sleeve or explicit_targets) and length_cm != 0.0:
                sy *= max(0.3, (height + length_cm / 100.0) / height)

            # Smooth vertical width-profile deformation
            def transform_pt(px: float, py: float) -> list[float]:
                v = (py - y_min) / height
                sx_local = scale_u
                if is_bodice or explicit_targets:
                    if waist_cm != 0.0 and not is_skirt and not is_trouser:
                        w_waist = max(0.0, 1.0 - v / 0.65)
                        sx_local += w_waist * ((waist_cm / 100.0) / (2.0 * width))
                    if bust_cm != 0.0:
                        w_bust = math.exp(-((v - 0.65) / 0.35) ** 2)
                        sx_local += w_bust * ((bust_cm / 100.0) / (2.0 * width))
                if is_skirt or is_trouser:
                    if waist_cm != 0.0:
                        w_top = max(0.0, (v - 0.45) / 0.55)
                        denom = (4.0 if is_trouser else 2.0) * width
                        sx_local += w_top * ((waist_cm / 100.0) / denom)
                    if hip_cm != 0.0:
                        hip_v = 0.72 if is_trouser else 0.65
                        w_hip = math.exp(-((v - hip_v) / 0.35) ** 2)
                        denom = (4.0 if is_trouser else 2.0) * width
                        sx_local += w_hip * ((hip_cm / 100.0) / denom)
                sx_local = max(0.35, sx_local)
                nx = cx + (px - cx) * sx_local
                ny = y_min + (py - y_min) * sy
                return [round(nx, 5), round(ny, 5)]

            new_loop = [transform_pt(float(p[0]), float(p[1])) for p in pts]
            new_xs = [p[0] for p in new_loop]
            new_ys = [p[1] for p in new_loop]
            new_w = max(new_xs) - min(new_xs)
            new_h = max(new_ys) - min(new_ys)

            if (
                abs(new_w - width) < 1e-6
                and abs(new_h - height) < 1e-6
                and np.allclose(new_loop, pts, atol=1e-6)
            ):
                continue

            panel["outer_loop"] = new_loop
            panel["holes"] = [
                [transform_pt(float(p[0]), float(p[1])) for p in h]
                for h in panel.get("holes", [])
            ]
            for il in panel.get("internal_lines", []):
                il["points_2d"] = [transform_pt(float(p[0]), float(p[1])) for p in il["points_2d"]]
            for z in panel.get("zones", []):
                z["polygon_2d"] = [transform_pt(float(p[0]), float(p[1])) for p in z["polygon_2d"]]
            for anc in panel.get("anchors", []):
                if "pos" in anc:
                    anc["pos"] = transform_pt(float(anc["pos"][0]), float(anc["pos"][1]))
            if panel.get("cut_loop") or float(panel.get("seam_allowance_default_mm", 0.0) or 0.0) > 0.0:
                panel["cut_loop"] = compute_cut_loop(panel).get("cut_loop", [])

            changes.append(
                {
                    "panel_id": panel["id"],
                    "width_before_m": round(width, 5),
                    "width_after_m": round(new_w, 5),
                    "height_before_m": round(height, 5),
                    "height_after_m": round(new_h, 5),
                }
            )

        project.last_drape = None
        project.active_stage = 3
        label = f"Adjust fit across {len(changes)} panel(s)"
        entry = project.history.push(project.spec, label=label, command_kind="adjust_fit", summary={"modified": len(changes)})
        return CommandResult(
            ok=True,
            command="adjust_fit",
            stage=3,
            summary=label,
            data={"modified_panels": changes, "modified_count": len(changes)},
            state_hash=entry.state_hash,
        )

    def _cmd_edit_panel(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        spec = project.spec
        op = str(params.get("op") or "").strip()
        if op not in SUPPORTED_EDIT_PANEL_OPS:
            raise ValueError(
                f"Unsupported edit_panel op '{op}'. Supported ({len(SUPPORTED_EDIT_PANEL_OPS)}): "
                f"{sorted(SUPPORTED_EDIT_PANEL_OPS)}"
            )
        panel_id = str(params.get("panel_id", "*"))
        args: dict[str, Any] = dict(params.get("args") or {})
        for k, v in params.items():
            if k not in ("panel_id", "op", "args") and k not in args:
                args[k] = v

        mutated = True
        remap_stats: dict[str, Any] | None = None
        obs: dict[str, Any]

        # --- Global / creation ops ---
        if op == "export_aama_dxf":
            mutated = False
            target_panels = [project.get_panel(panel_id)] if panel_id != "*" else list(spec["panels"])
            res = pattern_op({"op": "export_aama_dxf", "panels": target_panels})
            dxf_text = res["dxf"]
            dxf_bytes = len(dxf_text.encode("utf-8"))
            out_path = args.get("output_path")
            if out_path:
                p = Path(out_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(dxf_text, encoding="utf-8")
                obs = {"op": op, "path": str(p), "bytes": dxf_bytes, "panel_count": res["panel_count"]}
            else:
                obs = {"op": op, "panel_count": res["panel_count"], "dxf_bytes": dxf_bytes, "dxf": dxf_text}
        elif op == "import_aama_dxf":
            dxf_text = args.get("dxf_text")
            if dxf_text is None and args.get("input_path"):
                dxf_text = Path(args["input_path"]).read_text(encoding="utf-8")
            if not dxf_text:
                raise ValueError("import_aama_dxf requires args.dxf_text or args.input_path")
            res = pattern_op(
                {
                    "op": "import_aama_dxf",
                    "dxf_text": dxf_text,
                    "fabric": str(args.get("fabric", "cotton_poplin")),
                    "pd_mm": float(args.get("pd_mm", 25.0)),
                }
            )
            imported = res["panels"]
            spec["panels"].extend(imported)
            obs = {"op": op, "imported_ids": [p["id"] for p in imported], "count": len(imported)}
        elif op == "export_rul":
            mutated = False
            table = args.get("table")
            if table is None:
                p_ref = project.get_panel(panel_id)
                table = {
                    "base_size": str(args.get("base_size", "M")),
                    "sizes": list(args.get("sizes", ["XS", "S", "M", "L", "XL"])),
                    "rules": list(p_ref.get("grading_rules") or []),
                }
            res = export_rul(panel_id, table)
            rul_text = res["rul"]
            rul_bytes = len(rul_text.encode("utf-8"))
            out_path = args.get("output_path")
            if out_path:
                p = Path(out_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(rul_text, encoding="utf-8")
                obs = {"op": op, "path": str(p), "bytes": rul_bytes, "panel_count": 1, "rule_count": res["rule_count"]}
            else:
                obs = {"op": op, "panel_id": panel_id, "rule_count": res["rule_count"], "bytes": rul_bytes, "rul": rul_text}
        elif op == "import_rul":
            rul_text = args.get("rul_text")
            if rul_text is None and args.get("input_path"):
                rul_text = Path(args["input_path"]).read_text(encoding="utf-8")
            if not rul_text:
                raise ValueError("import_rul requires args.rul_text or args.input_path")
            table = import_rul(rul_text)
            if panel_id != "*":
                p_ref = project.get_panel(panel_id)
                p_ref["grading_rules"] = list(table.get("rules", []))
            obs = {
                "op": op,
                "panel_id": panel_id,
                "base_size": table["base_size"],
                "sizes": table["sizes"],
                "rule_count": len(table.get("rules", [])),
                "table": table,
            }
        elif op == "extract_obj_uv":
            obj_text = args.get("obj_text")
            if obj_text is None and args.get("input_path"):
                obj_text = Path(args["input_path"]).read_text(encoding="utf-8")
            if not obj_text:
                raise ValueError("extract_obj_uv requires args.obj_text or args.input_path")
            res = pattern_op(
                {
                    "op": "extract_obj_uv",
                    "obj_text": obj_text,
                    "uv_scale_m": float(args.get("uv_scale_m", 1.0)),
                    "fabric": str(args.get("fabric", "cotton_poplin")),
                    "pd_mm": float(args.get("pd_mm", 25.0)),
                }
            )
            extracted = res.get("panels", [])
            spec["panels"].extend(extracted)
            obs = {"op": op, "extracted_ids": [p["id"] for p in extracted], "count": len(extracted)}
        elif op == "draft_set_in_sleeve":
            req_s: dict[str, Any] = {
                "op": "draft_set_in_sleeve",
                "panel_id": panel_id,
                "ease_m": float(args.get("ease_m", 0.025)),
                "fabric": str(args.get("fabric", "cotton_poplin")),
                "layer": int(args.get("layer", 0)),
                "arm_group": str(args.get("arm_group", "arm_l")),
                "pd_mm": float(args.get("pd_mm", 25.0)),
            }
            if "measurements" in args:
                req_s["measurements"] = args["measurements"]
            res = pattern_op(req_s)
            if panel_id in set(project.panel_ids()):
                project.replace_panel(panel_id, res)
            else:
                spec["panels"].append(res)
            obs = {"op": op, "panel_id": res["id"], "vertex_count": len(res["outer_loop"])}
        elif op == "draft_patch_pocket":
            res = pattern_op(
                {
                    "op": "draft_patch_pocket",
                    "panel_id": panel_id,
                    "width_m": float(args.get("width_m", 0.12)),
                    "height_m": float(args.get("height_m", 0.14)),
                    "fabric": str(args.get("fabric", "cotton_poplin")),
                    "target_panel": str(args.get("target_panel", "bodice_front")),
                    "layer": int(args.get("layer", 1)),
                    "pd_mm": float(args.get("pd_mm", 25.0)),
                }
            )
            if panel_id in set(project.panel_ids()):
                project.replace_panel(panel_id, res)
            else:
                spec["panels"].append(res)
            obs = {
                "op": op,
                "panel_id": res["id"],
                "layer": res["layer"],
                "named_edges": [e["name"] for e in res.get("named_edges", [])],
            }
        elif op == "flatten_3d_patch":
            res = pattern_op(
                {
                    "op": "flatten_3d_patch",
                    "panel_id": panel_id,
                    "fabric": str(args.get("fabric", "cotton_poplin")),
                    "verts_3d": args["verts_3d"],
                    "triangles": args["triangles"],
                    "pd_mm": float(args.get("pd_mm", 25.0)),
                    "arap_iters": int(args.get("arap_iters", 8)),
                }
            )
            spec["panels"].append(res["panel"])
            obs = {
                "op": op,
                "panel_id": res["panel"]["id"],
                "area_distortion_pct": res["area_distortion_pct"],
                "angle_distortion_deg": res["angle_distortion_deg"],
            }
        elif op == "add_pleats":
            res = pattern_op(
                {
                    "op": "generate_pleats",
                    "panel_id": panel_id,
                    "finished_width_m": float(args.get("finished_width_m", 0.40)),
                    "height_m": float(args.get("height_m", 0.50)),
                    "pleat_count": int(args.get("pleat_count", 4)),
                    "pleat_depth_m": float(args.get("pleat_depth_m", 0.025)),
                    "kind": str(args.get("kind", "knife")),
                    "fabric": str(args.get("fabric", "cotton_poplin")),
                    "pd_mm": float(args.get("pd_mm", 25.0)),
                }
            )
            if panel_id in set(project.panel_ids()):
                project.replace_panel(panel_id, res)
            else:
                spec["panels"].append(res)
            obs = {"op": op, "panel_id": res["id"], "internal_lines": len(res.get("internal_lines", []))}
        elif op == "add_symmetry_link":
            source_id = str(args.get("source_panel", panel_id))
            linked_id = str(args["linked_panel"])
            _ = project.get_panel(source_id)
            _ = project.get_panel(linked_id)
            relation = args.get("relation") or {"kind": "symmetric_mirror_x", "axis_x": float(args.get("axis_x", 0.0))}
            link = {
                "id": str(args.get("id", f"sym_{source_id}_{linked_id}")),
                "source_panel": source_id,
                "linked_panel": linked_id,
                "relation": relation,
                "mirror_seams": bool(args.get("mirror_seams", True)),
            }
            spec.setdefault("symmetry_links", []).append(link)
            group_id = str(args.get("symmetry_group", link["id"]))
            project.get_panel(source_id)["symmetry_group"] = group_id
            project.get_panel(linked_id)["symmetry_group"] = group_id
            obs = {"op": op, "link": link, "total_links": len(spec["symmetry_links"])}
        elif op == "propagate_symmetry":
            _ = project.get_panel(panel_id)
            links = args.get("links") if "links" in args else spec.get("symmetry_links", [])
            res = propagate_symmetry(spec["panels"], spec.get("seams", []), panel_id, list(links))
            spec["panels"] = res["panels"]
            spec["seams"] = res["seams"]
            remap_stats = res.get("remap_report")
            obs = {
                "op": op,
                "edited_panel_id": panel_id,
                "panel_count": len(spec["panels"]),
                "seam_count": len(spec["seams"]),
                "remap_report": remap_stats,
            }
        else:
            # --- Per-panel ops requiring existing panel_id ---
            panel = project.get_panel(panel_id)
            if op == "scale_ease":
                sx = float(args.get("sx", 1.05))
                sy = float(args.get("sy", 1.0))
                panel["outer_loop"] = [[round(x * sx, 5), round(y * sy, 5)] for x, y in panel["outer_loop"]]
                obs = {"op": op, "panel_id": panel["id"], "vertex_count": len(panel["outer_loop"])}
            elif op == "set_particle_distance":
                panel["particle_distance_mm"] = float(args["particle_distance_mm"])
                obs = {"op": op, "panel_id": panel["id"], "particle_distance_mm": panel["particle_distance_mm"]}
            elif op == "set_mesh_mode":
                panel["mesh_mode"] = str(args["mesh_mode"])
                obs = {"op": op, "panel_id": panel["id"], "mesh_mode": panel["mesh_mode"]}
            elif op == "set_layer":
                panel["layer"] = int(args["layer"])
                obs = {"op": op, "panel_id": panel["id"], "layer": panel["layer"]}
            elif op == "add_local_zone":
                panel.setdefault("zones", []).append(args["zone"])
                obs = {"op": op, "panel_id": panel["id"], "zone_count": len(panel["zones"])}
            elif op == "add_internal_line":
                line = {
                    "id": str(args["id"]),
                    "points_2d": [[float(pt[0]), float(pt[1])] for pt in args["points_2d"]],
                    "fold_angle_deg": args.get("fold_angle_deg"),
                    "fold_strength": float(args.get("fold_strength", 0.0)),
                }
                panel.setdefault("internal_lines", []).append(line)
                obs = {
                    "op": op,
                    "panel_id": panel["id"],
                    "line_id": line["id"],
                    "internal_line_count": len(panel["internal_lines"]),
                }
            elif op == "add_internal_dart":
                cx, cy = args.get("center_xy", [0.0, 0.15])
                res = add_internal_dart_native(
                    panel,
                    [float(cx), float(cy)],
                    float(args.get("length_m", 0.12)),
                    float(args.get("width_m", 0.02)),
                    dart_id=str(args.get("dart_id", f"internal_dart_{len(panel.get('internal_lines', []))}")),
                )
                project.replace_panel(panel_id, res["panel"])
                spec.setdefault("seams", []).append(res["dart_seam"])
                obs = {
                    "op": op,
                    "panel_id": res["panel"]["id"],
                    "dart_seam_id": res["dart_seam"]["id"],
                    "internal_line_count": len(res["panel"].get("internal_lines", [])),
                }
            elif op == "add_local_refinement":
                panel.setdefault("local_refinements", []).append(args["refinement"])
                obs = {"op": op, "panel_id": panel["id"], "refinement_count": len(panel["local_refinements"])}
            elif op == "translate_loop":
                dx = float(args.get("dx", 0.0))
                dy = float(args.get("dy", 0.0))
                panel["outer_loop"] = [[round(x + dx, 5), round(y + dy, 5)] for x, y in panel["outer_loop"]]
                obs = {"op": op, "panel_id": panel["id"], "vertex_count": len(panel["outer_loop"])}
            elif op == "walk_edge":
                mutated = False
                panel_b = project.get_panel(str(args["panel_b_id"]))
                rep = pattern_op(
                    {
                        "op": "walk_edge",
                        "panel_a": panel,
                        "edge_a": str(args["edge_a"]),
                        "panel_b": panel_b,
                        "edge_b": str(args["edge_b"]),
                    }
                )
                obs = {"op": op, "panel_id": panel_id, "walk_report": rep}
            elif op == "walk_pattern":
                mutated = False
                mobile = project.get_panel(str(args["mobile_panel_id"]))
                frame = walk_pattern(
                    panel,
                    str(args["stat_edge"]),
                    mobile,
                    str(args["mob_edge"]),
                    u_walk=float(args.get("u_walk", 0.5)),
                )
                obs = {"op": op, "panel_id": panel_id, "walk_frame": frame}
            elif op == "true_edge":
                updated = pattern_op(
                    {
                        "op": "true_edge",
                        "panel": panel,
                        "edge_name": str(args["edge_name"]),
                        "target_length_m": float(args["target_length_m"]),
                    }
                )
                project.replace_panel(panel_id, updated)
                obs = {"op": op, "panel_id": updated["id"], "vertex_count": len(updated["outer_loop"])}
            elif op == "round_corner":
                updated = pattern_op(
                    {
                        "op": "round_corner",
                        "panel": panel,
                        "vertex_idx": int(args["vertex_idx"]),
                        "radius_m": float(args["radius_m"]),
                        "segments": int(args.get("segments", 6)),
                    }
                )
                project.replace_panel(panel_id, updated)
                obs = {"op": op, "panel_id": updated["id"], "vertex_count": len(updated["outer_loop"])}
            elif op == "offset_internal_line":
                updated = pattern_op(
                    {
                        "op": "offset_internal_line",
                        "panel": panel,
                        "line_name": str(args.get("line_name", f"{panel_id}_offset")),
                        "offset_m": float(args["offset_m"]),
                        "fold_angle_deg": args.get("fold_angle_deg"),
                        "fold_strength": float(args.get("fold_strength", 0.0)),
                    }
                )
                project.replace_panel(panel_id, updated)
                obs = {"op": op, "panel_id": updated["id"], "internal_line_count": len(updated.get("internal_lines", []))}
            elif op == "add_seam_allowance":
                updated = pattern_op(
                    {
                        "op": "add_seam_allowance",
                        "panel": panel,
                        "allowance_m": float(args.get("allowance_m", 0.01)),
                    }
                )
                project.replace_panel(panel_id, updated)
                obs = {
                    "op": op,
                    "panel_id": updated["id"],
                    "cut_loop_vertex_count": len(updated.get("cut_loop") or []),
                }
            elif op == "set_edge_seam_allowance":
                updated = set_edge_seam_allowance(panel, str(args["edge_name"]), float(args["allowance_mm"]))
                project.replace_panel(panel_id, updated)
                obs = {"op": op, "panel_id": updated["id"], "edge_name": str(args["edge_name"])}
            elif op == "promote_to_brep":
                updated = promote_to_brep(panel)
                project.replace_panel(panel_id, updated)
                obs = {
                    "op": op,
                    "panel_id": updated["id"],
                    "anchor_count": len(updated.get("anchors", [])),
                    "curve_edge_count": len(updated.get("curve_edges", [])),
                }
            elif op == "tessellate_brep":
                updated = tessellate_brep(panel, chord_tol_m=float(args.get("chord_tol_m", 0.001)))
                project.replace_panel(panel_id, updated)
                obs = {"op": op, "panel_id": updated["id"], "vertex_count": len(updated["outer_loop"])}
            elif op == "compute_cut_loop":
                res = compute_cut_loop(panel)
                panel["cut_loop"] = res["cut_loop"]
                obs = {"op": op, "panel_id": panel["id"], "cut_loop_vertex_count": len(res["cut_loop"])}
            elif op == "trace_internal_shape":
                traced = trace_internal_shape(
                    panel,
                    [str(x) for x in args["line_ids"]],
                    str(args.get("new_panel_id", f"{panel_id}_traced")),
                )
                spec["panels"].append(traced)
                obs = {
                    "op": op,
                    "source_panel_id": panel_id,
                    "new_panel_id": traced["id"],
                    "vertex_count": len(traced["outer_loop"]),
                }
            elif op == "convert_line_to_hole":
                updated = convert_line_to_hole(panel, str(args["line_id"]))
                project.replace_panel(panel_id, updated)
                obs = {"op": op, "panel_id": updated["id"], "hole_count": len(updated.get("holes", []))}
            elif op == "add_notch":
                notch = dict(args.get("notch") or args)
                updated = add_notch(panel, notch)
                project.replace_panel(panel_id, updated)
                obs = {"op": op, "panel_id": updated["id"], "notch_count": len(updated.get("notches", []))}
            elif op == "cut_and_sew":
                res = cut_and_sew(
                    panel,
                    args["cut_p0"],
                    args["cut_p1"],
                    str(args.get("new_id_a", f"{panel_id}_a")),
                    str(args.get("new_id_b", f"{panel_id}_b")),
                    str(args.get("seam_id", f"cut_seam_{panel_id}")),
                    sew=bool(args.get("sew", True)),
                )
                spec["panels"] = [p for p in spec["panels"] if p["id"] != panel_id]
                spec["panels"].extend([res["panel_a"], res["panel_b"]])
                remap_stats = _auto_remap_topology(project, res.get("remap_report"))
                if res.get("seam"):
                    spec.setdefault("seams", []).append(res["seam"])
                obs = {
                    "op": op,
                    "replaced_panel_id": panel_id,
                    "new_panels": [res["panel_a"]["id"], res["panel_b"]["id"]],
                    "seam_added": res["seam"]["id"] if res.get("seam") else None,
                    "remap_stats": remap_stats,
                }
            elif op == "cut_by_polyline":
                res = cut_by_polyline(
                    panel,
                    args["polyline"],
                    str(args.get("new_id_a", f"{panel_id}_a")),
                    str(args.get("new_id_b", f"{panel_id}_b")),
                    str(args.get("seam_id", f"poly_cut_{panel_id}")),
                    sew=bool(args.get("sew", True)),
                )
                spec["panels"] = [p for p in spec["panels"] if p["id"] != panel_id]
                spec["panels"].extend([res["panel_a"], res["panel_b"]])
                remap_stats = _auto_remap_topology(project, res.get("remap_report"))
                if res.get("seam"):
                    spec.setdefault("seams", []).append(res["seam"])
                obs = {
                    "op": op,
                    "replaced_panel_id": panel_id,
                    "new_panels": [res["panel_a"]["id"], res["panel_b"]["id"]],
                    "seam_added": res["seam"]["id"] if res.get("seam") else None,
                    "remap_stats": remap_stats,
                }
            elif op == "merge_panels":
                panel_b_id = str(args["panel_b_id"])
                panel_b = project.get_panel(panel_b_id)
                merged = merge_panels(
                    panel,
                    str(args["edge_a"]),
                    panel_b,
                    str(args["edge_b"]),
                    str(args.get("merged_id", f"{panel_id}_merged")),
                )
                rr = merged.pop("remap_report", None)
                spec["panels"] = [p for p in spec["panels"] if p["id"] not in (panel_id, panel_b_id)]
                spec["panels"].append(merged)
                remap_stats = _auto_remap_topology(project, rr)
                obs = {
                    "op": op,
                    "merged_id": merged["id"],
                    "vertex_count": len(merged["outer_loop"]),
                    "remap_stats": remap_stats,
                }
            elif op == "unfold":
                unfolded = unfold_panel(panel, str(args["fold_edge_name"]), str(args.get("new_id", panel_id)))
                rr = unfolded.pop("remap_report", None)
                project.replace_panel(panel_id, unfolded)
                remap_stats = _auto_remap_topology(project, rr)
                obs = {
                    "op": op,
                    "panel_id": unfolded["id"],
                    "vertex_count": len(unfolded["outer_loop"]),
                    "remap_stats": remap_stats,
                }
            elif op == "symmetric_clone":
                cloned = pattern_op(
                    {
                        "op": "symmetric_clone",
                        "panel": panel,
                        "new_id": str(args.get("new_id", f"{panel_id}_sym")),
                        "mirror_axis_x": args.get("mirror_axis_x"),
                    }
                )
                spec["panels"].append(cloned)
                obs = {"op": op, "source_panel_id": panel_id, "cloned_id": cloned["id"]}
            elif op == "add_edge_dart":
                res = add_edge_dart(
                    panel,
                    str(args["edge_name"]),
                    float(args.get("center_u", 0.5)),
                    float(args.get("dart_width_m", 0.025)),
                    float(args.get("dart_depth_m", 0.08)),
                    str(args.get("dart_name", "dart")),
                )
                project.replace_panel(panel_id, res["panel"])
                remap_stats = _auto_remap_topology(project, res.get("remap_report"))
                spec.setdefault("seams", []).append(res["dart_seam"])
                obs = {
                    "op": op,
                    "panel_id": panel_id,
                    "dart_seam_id": res["dart_seam"]["id"],
                    "remap_stats": remap_stats,
                }
            elif op == "rotate_dart":
                res = rotate_dart(
                    panel,
                    str(args["dart_leg_a"]),
                    str(args["dart_leg_b"]),
                    args["pivot_xy"],
                    str(args["target_edge_name"]),
                    target_u=float(args.get("target_u", 0.5)),
                )
                project.replace_panel(panel_id, res["panel"])
                remap_stats = _auto_remap_topology(project, res.get("remap_report"))
                obs = {
                    "op": op,
                    "panel_id": panel_id,
                    "rotated_angle_deg": res["rotated_angle_deg"],
                    "remap_stats": remap_stats,
                }
            elif op == "slash_and_spread":
                updated = slash_and_spread(
                    panel,
                    str(args["slash_edge_name"]),
                    float(args.get("slash_u", 0.5)),
                    args["hinge_xy"],
                    float(args.get("amount", 15.0)),
                    mode=str(args.get("mode", "pivot_angle_deg")),
                )
                rr = updated.pop("remap_report", None)
                project.replace_panel(panel_id, updated)
                remap_stats = _auto_remap_topology(project, rr)
                obs = {
                    "op": op,
                    "panel_id": updated["id"],
                    "vertex_count": len(updated["outer_loop"]),
                    "remap_stats": remap_stats,
                }
            elif op == "grade_panel":
                req_g: dict[str, Any] = {
                    "op": "grade_panel",
                    "panel": panel,
                    "size_steps": float(args.get("size_steps", 1.0)),
                }
                if "rules" in args:
                    req_g["rules"] = args["rules"]
                updated = pattern_op(req_g)
                project.replace_panel(panel_id, updated)
                obs = {"op": op, "panel_id": updated["id"], "vertex_count": len(updated["outer_loop"])}
            elif op == "grade_pointwise":
                rules = list(args.get("rules") or panel.get("grading_rules") or [])
                updated = grade_pointwise(panel, rules, size_steps=float(args.get("size_steps", 1.0)))
                project.replace_panel(panel_id, updated)
                obs = {"op": op, "panel_id": updated["id"], "vertex_count": len(updated["outer_loop"])}
            else:  # pragma: no cover
                raise ValueError(f"Unsupported edit_panel op '{op}'")

        project.active_stage = 3
        label = f"Edit panel '{panel_id}': {op}"
        if mutated:
            project.last_drape = None
            entry = project.history.push(project.spec, label=label, command_kind=f"edit_panel:{op}")
            h = entry.state_hash
        else:
            h = project.state_hash()

        return CommandResult(
            ok=True,
            command="edit_panel",
            stage=3,
            summary=label,
            data=obs,
            state_hash=h,
            remap_report=remap_stats,
        )

    def _cmd_add_component(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        component = str(params.get("component") or "").strip().lower()
        target_id = params.get("target_panel")
        spec = project.spec
        remap_stats: dict[str, Any] | None = None
        data: dict[str, Any]

        if component == "patch_pocket":
            if not target_id:
                target_id = project.panel_ids()[0]
            target = project.get_panel(str(target_id))
            pkt_w = float(params.get("width_m", 0.10))
            pkt_h = float(params.get("height_m", 0.11))
            pkt_id = str(params.get("panel_id") or params.get("pocket_id") or f"{target['id']}_pocket")
            fabric = str(params.get("fabric") or target.get("fabric", "cotton_poplin"))
            layer = int(params.get("layer", int(target.get("layer", 0)) + 1))
            pd_mm = float(params.get("pd_mm", min(30.0, float(target.get("particle_distance_mm", 30.0)))))

            pkt_panel = pattern_op(
                {
                    "op": "draft_patch_pocket",
                    "panel_id": pkt_id,
                    "width_m": pkt_w,
                    "height_m": pkt_h,
                    "fabric": fabric,
                    "target_panel": str(target["id"]),
                    "layer": layer,
                    "pd_mm": pd_mm,
                }
            )
            # Arrange pocket cleanly outside the target panel
            if isinstance(target.get("arrange"), dict):
                pkt_arr = copy.deepcopy(target["arrange"])
                pkt_arr["offset_mm"] = float(pkt_arr.get("offset_mm", 10.0)) + 10.0
                if "radial_offset_m" in pkt_arr:
                    pkt_arr["radial_offset_m"] = float(pkt_arr["radial_offset_m"]) + 0.012
                pkt_panel["arrange"] = pkt_arr

            if pkt_id in set(project.panel_ids()):
                project.replace_panel(pkt_id, pkt_panel)
            else:
                spec["panels"].append(pkt_panel)

            # Compute safe interior rectangle on target panel for 3 stitch lines
            xs = [float(pt[0]) for pt in target["outer_loop"]]
            ys = [float(pt[1]) for pt in target["outer_loop"]]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            if params.get("center_xy") is not None:
                cx, cy = float(params["center_xy"][0]), float(params["center_xy"][1])
            else:
                cu = float(params.get("center_u", 0.5))
                cv = float(params.get("center_v", 0.62))
                cx = x_min + cu * (x_max - x_min)
                cy = y_min + cv * (y_max - y_min)

            margin = 0.015
            half_w = min(pkt_w * 0.5, max(0.02, 0.5 * (x_max - x_min) - margin))
            half_h = min(pkt_h * 0.5, max(0.02, 0.5 * (y_max - y_min) - margin))
            cx = max(x_min + half_w + margin, min(x_max - half_w - margin, cx))
            cy = max(y_min + half_h + margin, min(y_max - half_h - margin, cy))
            x0, x1 = round(cx - half_w, 5), round(cx + half_w, 5)
            y0, y1 = round(cy - half_h, 5), round(cy + half_h, 5)

            stitch_defs = (
                ("bottom", f"{pkt_id}_stitch_bottom", [[x0, y0], [x1, y0]]),
                ("left", f"{pkt_id}_stitch_left", [[x0, y0], [x0, y1]]),
                ("right", f"{pkt_id}_stitch_right", [[x1, y0], [x1, y1]]),
            )
            il_list = target.setdefault("internal_lines", [])
            seams = spec.setdefault("seams", [])
            added_lines: list[str] = []
            added_seams: list[str] = []
            for edge_name, line_id, line_pts in stitch_defs:
                il_list = [ln for ln in il_list if ln["id"] != line_id]
                il_list.append(
                    {
                        "id": line_id,
                        "points_2d": line_pts,
                        "fold_angle_deg": None,
                        "fold_strength": 0.0,
                    }
                )
                added_lines.append(line_id)
                seam_id = f"{pkt_id}_attach_{edge_name}"
                seams[:] = [s for s in seams if s["id"] != seam_id]
                seams.append(
                    {
                        "id": seam_id,
                        "side_m": [{"panel": pkt_id, "edge": edge_name, "target": "boundary_edge"}],
                        "side_n": [{"panel": target["id"], "edge": line_id, "target": "internal_line"}],
                        "reverse": "auto",
                        "seam_type": "flat",
                        "weld": True,
                        "add_bend_across_weld": False,
                    }
                )
                added_seams.append(seam_id)
            target["internal_lines"] = il_list

            data = {
                "component": "patch_pocket",
                "panel_id": pkt_id,
                "target_panel": target["id"],
                "internal_lines_added": added_lines,
                "seams_added": added_seams,
            }

        elif component == "collar":
            style = str(params.get("style", "lapel"))
            fabric = str(params.get("fabric") or (project.get_panel(str(target_id))["fabric"] if target_id else "wool_melton"))
            layer = int(params.get("layer", 2))
            pd_mm = float(params.get("pd_mm", 25.0))
            col_id = str(params.get("panel_id") or f"collar_{style}")
            collar = draft_collar(
                style=style,
                panel_id=col_id,
                body=project.body,
                fabric=fabric,
                layer=layer,
                particle_distance_mm=pd_mm,
            )
            if col_id in set(project.panel_ids()):
                project.replace_panel(col_id, collar)
            else:
                spec["panels"].append(collar)

            seams_added: list[str] = []
            if bool(params.get("auto_sew", True)):
                neck_target = None
                if target_id and target_id in set(project.panel_ids()):
                    cand = project.get_panel(str(target_id))
                    if "neckline" in project.named_edges(cand["id"]):
                        neck_target = cand["id"]
                else:
                    for p in spec["panels"]:
                        if p["id"] != col_id and "neckline" in {e["name"] for e in p.get("named_edges", [])}:
                            neck_target = p["id"]
                            break
                if neck_target is not None:
                    sid = f"{col_id}_attach_neck"
                    spec["seams"] = [s for s in spec.get("seams", []) if s["id"] != sid]
                    spec["seams"].append(
                        {
                            "id": sid,
                            "side_m": [{"panel": col_id, "edge": "neck_attach"}],
                            "side_n": [{"panel": neck_target, "edge": "neckline"}],
                            "reverse": "auto",
                            "seam_type": "flat",
                            "weld": True,
                            "add_bend_across_weld": True,
                        }
                    )
                    seams_added.append(sid)
            data = {"component": "collar", "style": style, "panel_id": col_id, "seams_added": seams_added}

        elif component == "sleeve":
            style = str(params.get("style", "set_in")).lower()
            side = str(params.get("side", "left")).lower()
            fabric = str(params.get("fabric") or (project.get_panel(str(target_id))["fabric"] if target_id else "cotton_poplin"))
            layer = int(params.get("layer", 0))
            pd_mm = float(params.get("pd_mm", 30.0))
            added_panels: list[str] = []
            added_seams: list[str] = []

            if style == "set_in":
                sl_id = str(params.get("panel_id") or f"sleeve_{side}")
                res = pattern_op(
                    {
                        "op": "draft_set_in_sleeve",
                        "panel_id": sl_id,
                        "ease_m": float(params.get("ease_m", 0.025)),
                        "fabric": fabric,
                        "layer": layer,
                        "arm_group": "arm_l" if side == "left" else "arm_r",
                        "pd_mm": pd_mm,
                    }
                )
                if sl_id in set(project.panel_ids()):
                    project.replace_panel(sl_id, res)
                else:
                    spec["panels"].append(res)
                added_panels.append(sl_id)
            elif style == "two_piece":
                top_p, under_p, sl_seams = draft_two_piece_jacket_sleeve(
                    side=side,
                    body=project.body,
                    profile=project.profile,
                    fabric=fabric,
                    layer=layer,
                    particle_distance_mm=pd_mm,
                )
                for sp in (top_p, under_p):
                    if sp["id"] in set(project.panel_ids()):
                        project.replace_panel(sp["id"], sp)
                    else:
                        spec["panels"].append(sp)
                    added_panels.append(sp["id"])
                for s in sl_seams:
                    spec["seams"] = [x for x in spec.get("seams", []) if x["id"] != s["id"]]
                    spec["seams"].append(s)
                    added_seams.append(s["id"])
            elif style == "raglan":
                rp = draft_raglan_sleeve(
                    side=side, body=project.body, profile=project.profile, fabric=fabric, layer=layer, particle_distance_mm=pd_mm
                )
                spec["panels"].append(rp)
                added_panels.append(rp["id"])
            elif style == "kimono":
                kp = draft_kimono_sleeve(
                    panel_id=str(params.get("panel_id") or f"kimono_{side}"),
                    body=project.body,
                    profile=project.profile,
                    fabric=fabric,
                    layer=layer,
                    particle_distance_mm=pd_mm,
                )
                spec["panels"].append(kp)
                added_panels.append(kp["id"])
            else:
                raise ValueError(f"Unsupported sleeve style '{style}'. Expected set_in|two_piece|raglan|kimono.")
            data = {"component": "sleeve", "style": style, "side": side, "panels_added": added_panels, "seams_added": added_seams}

        elif component == "dart":
            if not target_id:
                target_id = project.panel_ids()[0]
            panel = project.get_panel(str(target_id))
            kind = str(params.get("kind", "edge")).lower()
            if kind == "edge":
                edge_name = str(params.get("edge_name", "waist"))
                res = add_edge_dart(
                    panel,
                    edge_name,
                    float(params.get("center_u", 0.5)),
                    float(params.get("dart_width_m", 0.024)),
                    float(params.get("dart_depth_m", 0.09)),
                    str(params.get("dart_name", f"{panel['id']}_dart")),
                )
                project.replace_panel(panel["id"], res["panel"])
                remap_stats = _auto_remap_topology(project, res.get("remap_report"))
                spec.setdefault("seams", []).append(res["dart_seam"])
                data = {
                    "component": "dart",
                    "kind": "edge",
                    "target_panel": panel["id"],
                    "dart_seam_id": res["dart_seam"]["id"],
                }
            elif kind == "internal":
                xs = [float(p[0]) for p in panel["outer_loop"]]
                ys = [float(p[1]) for p in panel["outer_loop"]]
                default_c = [0.5 * (min(xs) + max(xs)), min(ys) + 0.38 * (max(ys) - min(ys))]
                cxy = params.get("center_xy", default_c)
                res = add_internal_dart_native(
                    panel,
                    [float(cxy[0]), float(cxy[1])],
                    float(params.get("length_m", 0.11)),
                    float(params.get("width_m", 0.02)),
                    dart_id=str(params.get("dart_id", f"{panel['id']}_internal_dart")),
                )
                project.replace_panel(panel["id"], res["panel"])
                spec.setdefault("seams", []).append(res["dart_seam"])
                data = {
                    "component": "dart",
                    "kind": "internal",
                    "target_panel": panel["id"],
                    "dart_seam_id": res["dart_seam"]["id"],
                }
            else:
                raise ValueError(f"Unsupported dart kind '{kind}'. Expected edge|internal.")

        elif component == "pleats":
            pleat_type = str(params.get("pleat_type") or params.get("kind") or "knife").lower()
            pleat_count = int(params.get("pleat_count", 4))
            pleat_depth_m = float(params.get("pleat_depth_m", 0.025))
            if bool(params.get("add_to_existing", False)) and target_id:
                panel = project.get_panel(str(target_id))
                add_pleat_lines(panel, pleat_type=pleat_type, pleat_count=pleat_count)
                data = {
                    "component": "pleats",
                    "panel_id": panel["id"],
                    "pleat_type": pleat_type,
                    "internal_line_count": len(panel.get("internal_lines", [])),
                }
            else:
                pid = str(params.get("panel_id") or target_id or f"pleated_panel_{pleat_type}")
                fabric = str(params.get("fabric", "wool_melton"))
                pd_mm = float(params.get("pd_mm", 30.0))
                if pleat_type in {"knife", "box", "inverted", "accordion"}:
                    res = pattern_op(
                        {
                            "op": "generate_pleats",
                            "panel_id": pid,
                            "finished_width_m": float(params.get("finished_width_m", 0.40)),
                            "height_m": float(params.get("height_m", 0.46)),
                            "pleat_count": pleat_count,
                            "pleat_depth_m": pleat_depth_m,
                            "kind": pleat_type,
                            "fabric": fabric,
                            "pd_mm": pd_mm,
                        }
                    )
                else:
                    res = draft_pleated_skirt_panel(
                        panel_id=pid,
                        waist_span_m=float(params.get("finished_width_m", 0.40)),
                        length_m=float(params.get("height_m", 0.46)),
                        pleat_type=pleat_type,
                        pleat_count=pleat_count,
                        pleat_depth_m=pleat_depth_m,
                        fabric=fabric,
                        particle_distance_mm=pd_mm,
                    )
                if pid in set(project.panel_ids()):
                    project.replace_panel(pid, res)
                else:
                    spec["panels"].append(res)
                data = {
                    "component": "pleats",
                    "panel_id": res["id"],
                    "pleat_type": pleat_type,
                    "internal_line_count": len(res.get("internal_lines", [])),
                }
        else:
            raise ValueError(
                f"Unsupported component '{component}'. Expected patch_pocket|collar|sleeve|dart|pleats."
            )

        project.last_drape = None
        project.active_stage = 3
        label = f"Add component '{component}'"
        entry = project.history.push(project.spec, label=label, command_kind=f"add_component:{component}", summary=data)
        return CommandResult(
            ok=True,
            command="add_component",
            stage=3,
            summary=label,
            data=data,
            state_hash=entry.state_hash,
            remap_report=remap_stats,
        )

    def _cmd_set_seam_allowance(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        default_mm = params.get("default_mm")
        edge_overrides = params.get("edge_overrides") or {}
        if default_mm is None and not edge_overrides:
            raise ValueError("set_seam_allowance requires 'default_mm' and/or 'edge_overrides'.")

        targets = _resolve_target_panels(project, params.get("panel_ids"), params.get("panel_id"))
        updated_reports: list[dict[str, Any]] = []

        for panel in targets:
            pid = panel["id"]
            cur = panel
            if default_mm is not None:
                mm = float(default_mm)
                if mm < 0.0:
                    raise ValueError(f"default_mm must be >= 0, got {mm}")
                cur = pattern_op({"op": "add_seam_allowance", "panel": cur, "allowance_m": mm / 1000.0})
                cur["seam_allowance_default_mm"] = mm

            if edge_overrides:
                if not cur.get("curve_edges"):
                    cur = promote_to_brep(cur)
                for edge_name, mm_val in edge_overrides.items():
                    mm = float(mm_val)
                    if mm < 0.0:
                        raise ValueError(f"Seam allowance for '{edge_name}' must be >= 0, got {mm}")
                    cur = set_edge_seam_allowance(cur, str(edge_name), mm)
                cl = compute_cut_loop(cur)
                cur["cut_loop"] = cl.get("cut_loop", [])
            elif default_mm is not None and not cur.get("cut_loop"):
                cl = compute_cut_loop(cur)
                cur["cut_loop"] = cl.get("cut_loop", [])

            project.replace_panel(pid, cur)
            updated_reports.append(
                {
                    "panel_id": pid,
                    "default_mm": float(cur.get("seam_allowance_default_mm", 0.0) or 0.0),
                    "sew_vertex_count": len(cur.get("outer_loop") or []),
                    "cut_vertex_count": len(cur.get("cut_loop") or []),
                }
            )

        project.active_stage = 3
        label = f"Set seam allowance on {len(updated_reports)} panel(s)"
        entry = project.history.push(project.spec, label=label, command_kind="set_seam_allowance")
        return CommandResult(
            ok=True,
            command="set_seam_allowance",
            stage=3,
            summary=label,
            data={"panels": updated_reports},
            state_hash=entry.state_hash,
        )

    def _cmd_add_notch(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        panel_id = str(params["panel_id"])
        panel = project.get_panel(panel_id)
        edge_name = str(params.get("edge_name") or params.get("edge") or "")
        if not edge_name:
            raise ValueError("add_notch requires 'edge_name' (or 'edge').")
        t_val = float(params.get("t", params.get("u", 0.5)))
        shape = str(params.get("shape", "slit"))
        depth_mm = float(params.get("depth_mm", 4.0))
        width_mm = float(params.get("width_mm", 3.0))
        count = int(params.get("count", 1))
        notch_id = str(
            params.get("notch_id")
            or params.get("id")
            or f"N_{panel_id}_{edge_name}_{len(panel.get('notches', []))}"
        )

        notch = {
            "id": notch_id,
            "edge": edge_name,
            "u": t_val,
            "shape": shape,
            "depth_mm": depth_mm,
            "width_mm": width_mm,
            "count": count,
        }
        updated = add_notch(panel, notch)
        project.replace_panel(panel_id, updated)
        project.active_stage = 3

        label = f"Add {shape} notch '{notch_id}' on {panel_id}.{edge_name} @ t={t_val:.2f}"
        entry = project.history.push(project.spec, label=label, command_kind="add_notch")
        return CommandResult(
            ok=True,
            command="add_notch",
            stage=3,
            summary=label,
            data={
                "panel_id": panel_id,
                "notch": notch,
                "notch_count": len(updated.get("notches", [])),
            },
            state_hash=entry.state_hash,
        )

    def _cmd_walk_edges(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        panel_a_id = str(params["panel_a"])
        edge_a = str(params["edge_a"])
        panel_b_id = str(params["panel_b"])
        edge_b = str(params["edge_b"])
        u_walk = float(params.get("u_walk", 0.5))
        true_mobile = bool(params.get("true_mobile", False))

        panel_a = project.get_panel(panel_a_id)
        panel_b = project.get_panel(panel_b_id)

        walk_report = pattern_op(
            {
                "op": "walk_edge",
                "panel_a": panel_a,
                "edge_a": edge_a,
                "panel_b": panel_b,
                "edge_b": edge_b,
            }
        )
        walk_frame = walk_pattern(panel_a, edge_a, panel_b, edge_b, u_walk=u_walk)

        trued = False
        if true_mobile and walk_report.get("length_a_m") is not None:
            updated_b = pattern_op(
                {
                    "op": "true_edge",
                    "panel": panel_b,
                    "edge_name": edge_b,
                    "target_length_m": float(walk_report["length_a_m"]),
                }
            )
            project.replace_panel(panel_b_id, updated_b)
            project.last_drape = None
            trued = True

        project.active_stage = 3
        diff_mm = float(walk_frame.get("arc_length_diff_mm", 0.0))
        label = f"Walk {panel_a_id}.{edge_a} vs {panel_b_id}.{edge_b} (diff={diff_mm:.2f} mm)"
        if trued:
            entry = project.history.push(project.spec, label=label + " [trued]", command_kind="walk_edges")
            h = entry.state_hash
        else:
            h = project.state_hash()

        return CommandResult(
            ok=True,
            command="walk_edges",
            stage=3,
            summary=label,
            data={
                "panel_a": panel_a_id,
                "edge_a": edge_a,
                "panel_b": panel_b_id,
                "edge_b": edge_b,
                "walk_report": walk_report,
                "walk_frame": walk_frame,
                "trued_mobile": trued,
            },
            state_hash=h,
        )

    # ------------------------------------------------------------------
    # Stage 4: Sewing & Arrange
    # ------------------------------------------------------------------
    def _cmd_manage_seam(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        spec = project.spec
        op = str(params.get("op", "add")).strip().lower()
        seams = spec.setdefault("seams", [])
        data: dict[str, Any]

        if op == "sync_notches":
            seam_id = params.get("seam_id") or params.get("id")
            if seam_id and seam_id != "*":
                target = next((s for s in seams if s["id"] == seam_id), None)
                if target is None:
                    raise KeyError(f"Seam '{seam_id}' not found.")
                res = sync_seam_anchors_from_notches(spec["panels"], seam=target)
                for idx, s in enumerate(seams):
                    if s["id"] == seam_id:
                        seams[idx] = res["seam"]
                        break
                data = {
                    "op": "sync_notches",
                    "seam_id": seam_id,
                    "anchors_synced": res["anchors_synced"],
                    "anchors": res["seam"].get("anchors", []),
                }
            else:
                res = sync_seam_anchors_from_notches(spec["panels"], seams=seams)
                spec["seams"] = res["seams"]
                data = {"op": "sync_notches", "seam_id": "*", "anchors_synced": res["anchors_synced"]}

        elif op == "remove":
            seam_id = str(params.get("seam_id") or params.get("id") or "")
            if not seam_id:
                raise ValueError("manage_seam(op='remove') requires 'seam_id'.")
            before = len(seams)
            spec["seams"] = [s for s in seams if s["id"] != seam_id]
            if len(spec["seams"]) == before:
                raise KeyError(f"Seam '{seam_id}' not found.")
            data = {"op": "remove", "seam_id": seam_id, "remaining_seams": len(spec["seams"])}

        elif op == "reverse":
            seam_id = str(params.get("seam_id") or params.get("id") or "")
            target = next((s for s in seams if s["id"] == seam_id), None)
            if target is None:
                raise KeyError(f"Seam '{seam_id}' not found.")
            if "reverse" in params:
                target["reverse"] = str(params["reverse"])
            else:
                cur = str(target.get("reverse", "auto"))
                target["reverse"] = "forward" if cur == "reversed" else "reversed"
            data = {"op": "reverse", "seam_id": seam_id, "reverse": target["reverse"]}

        elif op in {"add", "upsert"}:
            seam_id = str(params.get("seam_id") or params.get("id") or f"seam_{len(seams)}")
            side_m = params.get("side_m")
            side_n = params.get("side_n")
            if side_m is None and params.get("panel_a") and params.get("edge_a"):
                side_m = [
                    {
                        "panel": str(params["panel_a"]),
                        "edge": str(params["edge_a"]),
                        "target": str(params.get("target_a", "boundary_edge")),
                    }
                ]
            if side_n is None and params.get("panel_b") and params.get("edge_b"):
                side_n = [
                    {
                        "panel": str(params["panel_b"]),
                        "edge": str(params["edge_b"]),
                        "target": str(params.get("target_b", "boundary_edge")),
                    }
                ]

            existing = next((s for s in seams if s["id"] == seam_id), None)
            if existing is None:
                if not side_m or not side_n:
                    raise ValueError(
                        "manage_seam(op='add') requires side_m/side_n (or panel_a/edge_a & panel_b/edge_b)."
                    )
                existing = {
                    "id": seam_id,
                    "side_m": copy.deepcopy(side_m),
                    "side_n": copy.deepcopy(side_n),
                    "reverse": str(params.get("reverse", "auto")),
                    "seam_type": str(params.get("seam_type", "flat")),
                    "weld": bool(params.get("weld", True)),
                    "add_bend_across_weld": bool(params.get("add_bend_across_weld", True)),
                }
                seams.append(existing)
                created = True
            else:
                created = False
                if side_m is not None:
                    existing["side_m"] = copy.deepcopy(side_m)
                if side_n is not None:
                    existing["side_n"] = copy.deepcopy(side_n)

            for k in (
                "seam_type",
                "reverse",
                "fold_angle_deg",
                "fold_strength",
                "anchors",
                "sublayer",
                "weld",
                "add_bend_across_weld",
                "compliance",
                "tape",
            ):
                if k in params:
                    existing[k] = copy.deepcopy(params[k])
            data = {
                "op": op,
                "seam_id": existing["id"],
                "created": created,
                "seam_type": existing.get("seam_type"),
                "reverse": existing.get("reverse"),
            }
        else:
            raise ValueError(f"Unsupported manage_seam op '{op}'. Expected add|upsert|remove|reverse|sync_notches.")

        project.last_drape = None
        project.active_stage = 4
        label = f"Manage seam ({op}: {data.get('seam_id', '*')})"
        entry = project.history.push(project.spec, label=label, command_kind=f"manage_seam:{op}")
        return CommandResult(
            ok=True,
            command="manage_seam",
            stage=4,
            summary=label,
            data=data,
            state_hash=entry.state_hash,
        )

    def _cmd_arrange_panel(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        panel_id = str(params["panel_id"])
        panel = project.get_panel(panel_id)
        arrange = params.get("arrange") or params.get("arrange_spec")
        if not isinstance(arrange, dict):
            raise ValueError("arrange_panel requires an 'arrange' dict.")
        if bool(params.get("merge", False)) and isinstance(panel.get("arrange"), dict):
            merged = copy.deepcopy(panel["arrange"])
            merged.update(copy.deepcopy(arrange))
            panel["arrange"] = merged
        else:
            panel["arrange"] = copy.deepcopy(arrange)

        project.last_drape = None
        project.active_stage = 4
        label = f"Arrange panel '{panel_id}' ({panel['arrange'].get('kind', 'custom')})"
        entry = project.history.push(project.spec, label=label, command_kind="arrange_panel")
        return CommandResult(
            ok=True,
            command="arrange_panel",
            stage=4,
            summary=label,
            data={"panel_id": panel_id, "arrange": copy.deepcopy(panel["arrange"])},
            state_hash=entry.state_hash,
        )

    def _cmd_add_trim(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        trim = copy.deepcopy(params.get("trim") or params)
        if "kind" not in trim or "id" not in trim:
            raise ValueError("add_trim requires 'kind' and 'id'.")
        trims = project.spec.setdefault("trims", [])
        trims[:] = [t for t in trims if t.get("id") != trim["id"]]
        trims.append(trim)
        project.last_drape = None
        project.active_stage = 4
        label = f"Add trim '{trim['id']}' ({trim['kind']})"
        entry = project.history.push(project.spec, label=label, command_kind="add_trim")
        return CommandResult(
            ok=True,
            command="add_trim",
            stage=4,
            summary=label,
            data={"trim": trim, "trim_count": len(trims)},
            state_hash=entry.state_hash,
        )

    # ------------------------------------------------------------------
    # Stage 5: Fabric & Drape
    # ------------------------------------------------------------------
    def _cmd_assign_fabric(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        fab = params.get("fabric")
        zone = params.get("zone")
        if fab is None and zone is None:
            raise ValueError("assign_fabric requires 'fabric' and/or 'zone'.")

        targets = _resolve_target_panels(project, params.get("panel_ids"), params.get("panel_id"))
        fabric_name: str | None = None
        if isinstance(fab, str):
            if fab not in (project.spec.get("fabrics") or {}):
                _ = self.fabrics.get(fab)  # fail-fast on unknown preset
            fabric_name = fab
        elif isinstance(fab, dict):
            fabric_name = str(fab.get("name") or f"custom_fabric_{len(project.spec.get('fabrics', {}))}")
            project.spec.setdefault("fabrics", {})[fabric_name] = copy.deepcopy(fab)
        elif fab is not None:
            raise ValueError("'fabric' must be a preset name string or a FabricPhysicsV2 dict.")

        updated_ids: list[str] = []
        for p in targets:
            if fabric_name is not None:
                p["fabric"] = fabric_name
            if isinstance(zone, dict):
                p.setdefault("zones", []).append(copy.deepcopy(zone))
            updated_ids.append(p["id"])

        project.last_drape = None
        project.active_stage = 5
        label = f"Assign fabric '{fabric_name or 'zone-only'}' to {len(updated_ids)} panel(s)"
        entry = project.history.push(project.spec, label=label, command_kind="assign_fabric")
        return CommandResult(
            ok=True,
            command="assign_fabric",
            stage=5,
            summary=label,
            data={"panel_ids": updated_ids, "fabric": fabric_name, "zone_added": zone is not None},
            state_hash=entry.state_hash,
        )

    def _cmd_simulate_drape(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        spec_v3 = project.spec.get("solver_v3") if isinstance(project.spec.get("solver_v3"), dict) else {}
        default_paradigm = str(spec_v3.get("paradigm") or "avbd_schur_paa")
        paradigm = str(params.get("solver_paradigm") or params.get("paradigm") or default_paradigm).strip().lower()
        if paradigm not in {"avbd_schur_paa", "xpbd_legacy"}:
            raise ValueError(f"Unsupported solver_paradigm '{paradigm}'. Expected avbd_schur_paa|xpbd_legacy.")

        frames = int(params.get("steps", params.get("frames", 10)))
        substeps = int(params.get("substeps", 4))
        two_stage_weld = bool(params.get("two_stage_weld", True))
        pd_override = params.get("particle_distance_mm")

        mutated_spec = False
        if pd_override is not None:
            pd_val = float(pd_override)
            for p in project.spec.get("panels", []):
                p["particle_distance_mm"] = pd_val
            mutated_spec = True

        solver_cfg = dict(project.spec.get("solver") or {})
        solver_cfg["frames"] = max(1, frames)
        solver_cfg["substeps"] = max(1, substeps)
        solver_cfg["two_stage_weld"] = two_stage_weld
        project.spec["solver"] = solver_cfg

        if paradigm == "avbd_schur_paa":
            v3_cfg = dict(project.spec.get("solver_v3") or {})
            v3_cfg["paradigm"] = "avbd_schur_paa"
            v3_cfg["contact_mode"] = str(params.get("contact_mode") or v3_cfg.get("contact_mode") or "barrier_filtered_thickness")
            v3_cfg["strain_model"] = str(params.get("strain_model") or v3_cfg.get("strain_model") or "cubic_inexact_i5")
            if isinstance(params.get("solver_v3"), dict):
                v3_cfg.update(params["solver_v3"])
            project.spec["solver_v3"] = v3_cfg
        else:
            v3_cfg = {
                "paradigm": "xpbd_legacy",
                "contact_mode": str(params.get("contact_mode") or "layer_shock_legacy"),
                "strain_model": str(params.get("strain_model") or "hard_clamp_legacy"),
            }
            project.spec["solver_v3"] = v3_cfg

        avatar_verts, avatar_tris = project.avatar_mesh()
        req = _build_rust_pipeline_request(
            project,
            avatar_verts=avatar_verts,
            avatar_tris=avatar_tris,
            pinned_vertices=params.get("pinned_vertices"),
        )
        rust_res = run_pipeline(req)
        strain_per_vertex = _compute_strain_per_vertex(rust_res)

        cur_hash = project.state_hash()
        project.last_drape = {
            "vertices": rust_res["positions_3d"],
            "triangles": rust_res["triangles"],
            "panel_meshes": rust_res["panel_meshes"],
            "panel_vertex_offsets": rust_res["panel_vertex_offsets"],
            "panel_ids": [pm["panel_id"] for pm in rust_res["panel_meshes"]],
            "strain_per_vertex": strain_per_vertex,
            "diagnostics": rust_res["diagnostics"],
            "report": rust_res["report"],
            "avatar_mesh": {"vertices": avatar_verts, "triangles": avatar_tris},
            "solver_paradigm": paradigm,
            "frames": frames,
            "state_hash": cur_hash,
        }
        project.active_stage = 5

        if mutated_spec:
            entry = project.history.push(
                project.spec,
                label=f"Update mesh density ({pd_override} mm) & simulate drape",
                command_kind="simulate_drape",
            )
            cur_hash = entry.state_hash
            project.last_drape["state_hash"] = cur_hash

        diag = rust_res["diagnostics"]
        label = (
            f"Simulated {frames} frames ({paradigm}): "
            f"V={len(rust_res['positions_3d'])}, seam_gap={diag['max_seam_gap_mm']:.2f}mm, "
            f"pen={diag['max_penetration_mm']:.2f}mm"
        )
        return CommandResult(
            ok=True,
            command="simulate_drape",
            stage=5,
            summary=label,
            data={
                "solver_paradigm": paradigm,
                "frames": frames,
                "vertex_count": len(rust_res["positions_3d"]),
                "triangle_count": len(rust_res["triangles"]),
                "panel_count": len(rust_res["panel_meshes"]),
                "diagnostics": diag,
                "report": rust_res["report"],
            },
            state_hash=cur_hash,
        )

    # ------------------------------------------------------------------
    # Stage 6: Fit Inspection & Undo/Redo/Rollback
    # ------------------------------------------------------------------
    def _cmd_inspect_diagnostics(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        include_mq = bool(params.get("include_mesh_quality", True))
        include_w = bool(params.get("include_wearability", True))
        panel_filter = str(params.get("panel_id", "*"))

        out: dict[str, Any] = {}
        mesh_ok = True
        wear_ok = True
        drape_ok = True

        if include_mq:
            targets = [project.get_panel(panel_filter)] if panel_filter != "*" else list(project.spec.get("panels", []))
            per_panel = {p["id"]: inspect_mesh_quality(p) for p in targets}
            min_angle = min((float(r["min_angle_deg"]) for r in per_panel.values()), default=0.0)
            total_slivers = sum(int(r["sliver_count_lt_10deg"]) for r in per_panel.values())
            mesh_ok = total_slivers == 0
            out["mesh_quality"] = {
                "panel_count": len(per_panel),
                "min_angle_deg": round(min_angle, 3),
                "total_sliver_count_lt_10deg": total_slivers,
                "panels": per_panel,
            }

        if include_w:
            w = wearability_gate(project.spec, body=project.body, profile=project.profile)
            wear_ok = bool(w["passed"])
            out["wearability"] = w

        if project.last_drape is not None:
            diag = project.last_drape.get("diagnostics") or {}
            rep = project.last_drape.get("report") or {}
            drape_ok = (
                int(diag.get("layer_inversions", 0)) == 0
                and int(diag.get("contact_overflow_count", 0)) == 0
                and bool(rep.get("passed", True))
            )
            out["drape"] = {
                "diagnostics": diag,
                "report": rep,
                "solver_paradigm": project.last_drape.get("solver_paradigm"),
                "vertex_count": len(project.last_drape.get("vertices") or []),
            }
        else:
            out["drape"] = None

        out["passed"] = bool(mesh_ok and wear_ok and drape_ok)
        project.active_stage = 6
        label = f"Diagnostics inspection (passed={out['passed']})"
        return CommandResult(
            ok=True,
            command="inspect_diagnostics",
            stage=6,
            summary=label,
            data=out,
            state_hash=project.state_hash(),
        )

    def _cmd_undo(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        restored = project.history.undo()
        project.spec = restored
        _sync_project_avatar_from_spec(project)
        project.last_drape = None
        project.active_stage = 6
        h = project.state_hash()
        return CommandResult(
            ok=True,
            command="undo",
            stage=6,
            summary=f"Undid to history index {project.history.cursor}",
            data={
                "cursor": project.history.cursor,
                "can_undo": project.history.can_undo,
                "can_redo": project.history.can_redo,
            },
            state_hash=h,
        )

    def _cmd_redo(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        restored = project.history.redo()
        project.spec = restored
        _sync_project_avatar_from_spec(project)
        project.last_drape = None
        project.active_stage = 6
        h = project.state_hash()
        return CommandResult(
            ok=True,
            command="redo",
            stage=6,
            summary=f"Redid to history index {project.history.cursor}",
            data={
                "cursor": project.history.cursor,
                "can_undo": project.history.can_undo,
                "can_redo": project.history.can_redo,
            },
            state_hash=h,
        )

    def _cmd_rollback(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        if "index" in params or "target_index" in params:
            idx = int(params.get("index", params.get("target_index")))
        elif "state_hash" in params:
            idx = project.history.find_index_by_hash(str(params["state_hash"]))
        else:
            raise ValueError("rollback requires 'index' (or 'target_index') or 'state_hash'.")

        restored = project.history.rollback_to(idx)
        project.spec = restored
        _sync_project_avatar_from_spec(project)
        project.last_drape = None
        project.active_stage = 6
        h = project.state_hash()
        return CommandResult(
            ok=True,
            command="rollback",
            stage=6,
            summary=f"Rolled back to history index {idx} ({h[:12]})",
            data={
                "cursor": project.history.cursor,
                "can_undo": project.history.can_undo,
                "can_redo": project.history.can_redo,
            },
            state_hash=h,
        )

    # ------------------------------------------------------------------
    # Stage 7: Grade & Export
    # ------------------------------------------------------------------
    def _cmd_grade_and_export(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        raw_sizes = params.get("sizes")
        sizes: list[str] = [str(s) for s in raw_sizes] if raw_sizes else [str(project.spec.get("size", "M"))]
        raw_formats = params.get("formats") or ["dxf", "rul", "obj", "mrproj", "spec_json"]
        formats = [str(f).strip().lower().lstrip(".") for f in raw_formats]
        valid_formats = {"dxf", "rul", "obj", "mrproj", "spec_json"}
        bad = [f for f in formats if f not in valid_formats]
        if bad:
            raise ValueError(f"Unsupported export format(s): {bad}. Expected subset of {sorted(valid_formats)}.")

        out_dir = Path(params.get("output_dir") or "/tmp/mrelay_export")
        out_dir.mkdir(parents=True, exist_ok=True)
        base_name = str(project.spec.get("name") or "garment").replace(" ", "_")

        # Build graded specs map
        graded_specs: dict[str, dict[str, Any]] = {}
        current_size = str(project.spec.get("size", "M"))
        for sz in sizes:
            if sz == current_size or sz not in SIZE_GRADE_SCALE:
                graded_specs[sz] = copy.deepcopy(project.spec)
                graded_specs[sz]["size"] = sz
            else:
                graded_specs[sz] = grade_garment(project.spec, sz)

        exported_files: dict[str, list[dict[str, Any]]] = {f: [] for f in formats}

        if "dxf" in formats:
            for sz, gspec in graded_specs.items():
                panels_for_dxf = []
                for p in gspec["panels"]:
                    pc = copy.deepcopy(p)
                    if not pc.get("cut_loop") and float(pc.get("seam_allowance_default_mm", 0.0) or 0.0) > 0.0:
                        pc["cut_loop"] = compute_cut_loop(pc).get("cut_loop", [])
                    panels_for_dxf.append(pc)
                res = pattern_op({"op": "export_aama_dxf", "panels": panels_for_dxf})
                dxf_text = res["dxf"]
                safe_sz = sz.replace("/", "-")
                dxf_path = out_dir / f"{base_name}_{safe_sz}.dxf"
                dxf_path.write_text(dxf_text, encoding="utf-8")
                exported_files["dxf"].append(
                    {
                        "size": sz,
                        "path": str(dxf_path),
                        "bytes": len(dxf_text.encode("utf-8")),
                        "panel_count": res["panel_count"],
                    }
                )

        if "rul" in formats:
            rul_sizes = sizes if len(sizes) > 1 else ["XS", "S", "M", "L", "XL"]
            for p in project.spec.get("panels", []):
                pid = str(p["id"])
                rules = list(p.get("grading_rules") or []) or _synthesize_default_grade_rules(p)
                table = {
                    "base_size": current_size if current_size in rul_sizes else "M",
                    "sizes": rul_sizes,
                    "rules": rules,
                }
                res = export_rul(pid, table)
                rul_text = res["rul"]
                rul_path = out_dir / f"{base_name}_{pid}.rul"
                rul_path.write_text(rul_text, encoding="utf-8")
                exported_files["rul"].append(
                    {
                        "panel_id": pid,
                        "path": str(rul_path),
                        "bytes": len(rul_text.encode("utf-8")),
                        "rule_count": res["rule_count"],
                    }
                )

        if "obj" in formats:
            obj_path = out_dir / f"{base_name}.obj"
            if project.last_drape is not None and project.last_drape.get("vertices"):
                n_bytes = _write_obj_from_mesh(
                    obj_path,
                    project.last_drape["vertices"],
                    project.last_drape["triangles"],
                    project.last_drape.get("panel_meshes") or [],
                    project.last_drape.get("panel_vertex_offsets") or {},
                )
                v_cnt = len(project.last_drape["vertices"])
                t_cnt = len(project.last_drape["triangles"])
            else:
                av_v, av_t = project.avatar_mesh()
                req = _build_rust_pipeline_request(project, av_v, av_t)
                req["frames"] = 0
                with create_solver_session(req) as sess:
                    pos = sess.positions_view().tolist()
                    tris = sess.triangles_view().tolist()
                    uvs = sess.uv_view().tolist()
                n_bytes = _write_obj_from_mesh(
                    obj_path,
                    pos,
                    tris,
                    [{"panel_id": base_name, "uv": uvs, "triangles": tris}],
                    {base_name: 0},
                )
                v_cnt = len(pos)
                t_cnt = len(tris)
            exported_files["obj"].append(
                {"path": str(obj_path), "bytes": n_bytes, "vertex_count": v_cnt, "triangle_count": t_cnt}
            )

        if "mrproj" in formats:
            mr_path = out_dir / f"{base_name}.mrproj"
            info = project.save_mrproj(mr_path)
            exported_files["mrproj"].append(info)

        if "spec_json" in formats:
            for sz, gspec in graded_specs.items():
                safe_sz = sz.replace("/", "-")
                sp_path = out_dir / f"{base_name}_{safe_sz}_spec.json"
                raw = json.dumps(gspec, indent=2, ensure_ascii=False)
                sp_path.write_text(raw, encoding="utf-8")
                exported_files["spec_json"].append(
                    {"size": sz, "path": str(sp_path), "bytes": len(raw.encode("utf-8"))}
                )

        project.active_stage = 7
        total_files = sum(len(v) for v in exported_files.values())
        label = f"Exported {total_files} file(s) ({', '.join(formats)}) to {out_dir}"
        return CommandResult(
            ok=True,
            command="grade_and_export",
            stage=7,
            summary=label,
            data={
                "output_dir": str(out_dir),
                "sizes": sizes,
                "formats": formats,
                "files": exported_files,
                "total_files": total_files,
            },
            state_hash=project.state_hash(),
        )

    # ------------------------------------------------------------------
    # v0.4.0 MD Core, Raw Pattern Ingestion, Avatar OBJ, UV & 3D Export
    # ------------------------------------------------------------------
    @staticmethod
    def _validate_finite_vec(val: Any, dim: int, label: str) -> list[float]:
        if not isinstance(val, (list, tuple)) or len(val) != dim:
            raise ValueError(f"'{label}' must be a {dim}-element numeric list.")
        out: list[float] = []
        for x in val:
            fx = float(x)
            if not math.isfinite(fx):
                raise ValueError(f"'{label}' contains non-finite value: {x}")
            out.append(fx)
        return out

    @staticmethod
    def _seam_touches_panels(seam: dict[str, Any], target_ids: set[str]) -> bool:
        for side in ("edge_a", "edge_b"):
            ref = seam.get(side)
            if isinstance(ref, dict) and str(ref.get("panel") or "") in target_ids:
                return True
        for side in ("side_m", "side_n", "edges_a", "edges_b"):
            refs = seam.get(side)
            if isinstance(refs, list):
                for ref in refs:
                    if isinstance(ref, dict) and str(ref.get("panel") or "") in target_ids:
                        return True
        for key in ("panel_a", "panel_b"):
            if str(seam.get(key) or "") in target_ids:
                return True
        return False

    @staticmethod
    def _seam_edge_pair_key(seam: dict[str, Any]) -> frozenset[tuple[str, str]] | None:
        ea = seam.get("edge_a")
        eb = seam.get("edge_b")
        if isinstance(ea, dict) and isinstance(eb, dict):
            pa, na = str(ea.get("panel") or ""), str(ea.get("edge") or "")
            pb, nb = str(eb.get("panel") or ""), str(eb.get("edge") or "")
            if pa and na and pb and nb:
                return frozenset({(pa, na), (pb, nb)})
        sm = seam.get("side_m")
        sn = seam.get("side_n")
        if isinstance(sm, list) and isinstance(sn, list) and len(sm) == 1 and len(sn) == 1:
            if isinstance(sm[0], dict) and isinstance(sn[0], dict):
                pa, na = str(sm[0].get("panel") or ""), str(sm[0].get("edge") or "")
                pb, nb = str(sn[0].get("panel") or ""), str(sn[0].get("edge") or "")
                if pa and na and pb and nb:
                    return frozenset({(pa, na), (pb, nb)})
        return None

    def _cmd_ingest_raw_pattern(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        import inspect

        source = params.get("source")
        if source is None:
            source = params.get("content")
        if source is None or (isinstance(source, str) and not source.strip()):
            raise ValueError("ingest_raw_pattern requires a non-empty 'source' (or 'content').")

        fmt = str(params.get("format") or "auto").strip().lower().lstrip(".")
        if fmt not in {"auto", "dxf", "svg", "garmentcode", "image"}:
            raise ValueError(
                f"Unsupported ingest format '{fmt}'. Expected auto|dxf|svg|garmentcode|image."
            )
        unit_override = params.get("unit_override")
        if unit_override is not None:
            unit_override = str(unit_override).strip().lower() or None
        auto_sew = bool(params.get("auto_sew", True))
        rdp_eps_mm = float(params.get("rdp_eps_mm", 0.0))
        px_per_mm = float(params["px_per_mm"]) if params.get("px_per_mm") is not None else None
        calibration_square_cm = float(params.get("calibration_square_cm", 10.0))
        fabric = str(params.get("fabric") or "cotton_poplin")
        if fabric not in (project.spec.get("fabrics") or {}):
            _ = self.fabrics.get(fabric)

        heal_report: dict[str, Any] = {}
        auto_seam_report: dict[str, Any] | None = None
        new_spec: dict[str, Any] | None = None
        new_panels: list[dict[str, Any]] = []
        new_seams: list[dict[str, Any]] = []
        resolved_fmt = fmt

        ingest_fn = None
        try:
            from ..ingest import ingest_raw_pattern as _ingest_fn  # type: ignore[import-not-found]

            ingest_fn = _ingest_fn
        except ImportError:
            ingest_fn = None

        if ingest_fn is not None:
            sig = inspect.signature(ingest_fn)
            candidate_kwargs: dict[str, Any] = {
                "source": source,
                "format": fmt,
                "fmt": fmt,
                "unit_override": unit_override,
                "auto_sew": auto_sew,
                "rdp_eps_mm": rdp_eps_mm,
                "px_per_mm": px_per_mm,
                "calibration_square_cm": calibration_square_cm,
                "fabric": fabric,
            }
            accepted_params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in accepted_params.values())
            if has_var_kw:
                call_kwargs = {
                    "source": source,
                    "format": fmt,
                    "unit_override": unit_override,
                    "auto_sew": auto_sew,
                    "rdp_eps_mm": rdp_eps_mm,
                    "px_per_mm": px_per_mm,
                    "calibration_square_cm": calibration_square_cm,
                    "fabric": fabric,
                }
            else:
                call_kwargs = {k: v for k, v in candidate_kwargs.items() if k in accepted_params}
            raw_res = ingest_fn(**call_kwargs)
            res_dict = raw_res.to_dict() if hasattr(raw_res, "to_dict") else dict(raw_res)
            heal_report = dict(res_dict.get("heal_report") or res_dict.get("report") or {})
            auto_seam_report = res_dict.get("auto_seam_report")
            resolved_fmt = str(res_dict.get("format") or heal_report.get("source_format") or fmt)
            if isinstance(res_dict.get("spec"), dict):
                new_spec = copy.deepcopy(res_dict["spec"])
                new_panels = list(new_spec.get("panels") or [])
                new_seams = list(new_spec.get("seams") or [])
            else:
                new_panels = copy.deepcopy(list(res_dict.get("panels") or []))
                new_seams = copy.deepcopy(list(res_dict.get("seams") or []))
        else:
            # Self-contained Rust fallback for DXF & GarmentCode JSON when mrelay_garment.ingest is absent
            src_text = str(source)
            stripped = src_text.lstrip()
            if resolved_fmt == "auto":
                if stripped.startswith("{"):
                    resolved_fmt = "garmentcode"
                elif stripped.startswith("<svg") or "<svg" in stripped[:512].lower():
                    resolved_fmt = "svg"
                elif "ENTITIES" in src_text or "LWPOLYLINE" in src_text or "POLYLINE" in src_text or "LINE" in src_text:
                    resolved_fmt = "dxf"
                else:
                    resolved_fmt = "dxf"

            if resolved_fmt == "dxf":
                healed = heal_dxf(src_text, unit_override=unit_override, rdp_eps_mm=rdp_eps_mm)
                new_panels = copy.deepcopy(list(healed.get("panels") or []))
                heal_report = dict(healed.get("report") or healed.get("heal_report") or {})
                for p in new_panels:
                    if not p.get("fabric") or p.get("fabric") == "default":
                        p["fabric"] = fabric
                if auto_sew and len(new_panels) >= 2:
                    inferred = auto_infer_seams(new_panels)
                    new_seams = copy.deepcopy(list(inferred.get("seams") or []))
                    auto_seam_report = {
                        "inferred_count": len(new_seams),
                        "report": inferred.get("report"),
                        "alerts": inferred.get("alerts") or [],
                    }
            elif resolved_fmt == "garmentcode":
                parsed = json.loads(src_text)
                if not isinstance(parsed, dict):
                    raise ValueError("GarmentCode JSON must be an object.")
                raw_panels = parsed.get("panels")
                if isinstance(raw_panels, list):
                    new_panels = copy.deepcopy(raw_panels)
                elif isinstance(raw_panels, dict):
                    for pid, pdata in raw_panels.items():
                        if isinstance(pdata, dict):
                            pobj = copy.deepcopy(pdata)
                            pobj.setdefault("id", str(pid))
                            pobj.setdefault("fabric", fabric)
                            new_panels.append(pobj)
                new_seams = copy.deepcopy(list(parsed.get("seams") or []))
                heal_report = {"source_format": "garmentcode", "panel_count": len(new_panels)}
                if auto_sew and not new_seams and len(new_panels) >= 2:
                    inferred = auto_infer_seams(new_panels)
                    new_seams = copy.deepcopy(list(inferred.get("seams") or []))
                    auto_seam_report = {
                        "inferred_count": len(new_seams),
                        "report": inferred.get("report"),
                        "alerts": inferred.get("alerts") or [],
                    }
            else:
                raise RuntimeError(
                    f"Raw pattern format '{resolved_fmt}' requires the mrelay_garment.ingest module (not installed)."
                )

        if not new_panels:
            raise ValueError(f"No valid 2D pattern panels extracted from {resolved_fmt} source.")

        for p in new_panels:
            if not p.get("fabric"):
                p["fabric"] = fabric

        if new_spec is not None:
            if not new_spec.get("fabrics"):
                new_spec["fabrics"] = copy.deepcopy(project.spec.get("fabrics") or {})
            if fabric not in new_spec["fabrics"]:
                new_spec["fabrics"][fabric] = self.fabrics.get(fabric)
            new_spec.setdefault("profile", project.profile)
            new_spec.setdefault("size", str(project.spec.get("size", "M")))
            new_spec.setdefault("avatar", copy.deepcopy(project.spec.get("avatar") or {}))
            new_spec.setdefault("name", f"ingested_{resolved_fmt}")
            project.spec = new_spec
            _sync_project_avatar_from_spec(project)
        else:
            fabrics_map = dict(project.spec.get("fabrics") or {})
            if fabric not in fabrics_map:
                fabrics_map[fabric] = self.fabrics.get(fabric)
            project.spec["fabrics"] = fabrics_map
            project.spec["panels"] = new_panels
            project.spec["seams"] = new_seams
            project.spec["elastics"] = []
            project.spec["trims"] = []
            project.spec["name"] = str(params.get("name") or f"ingested_{resolved_fmt}")

        project.last_drape = None
        project.active_stage = 2
        label = (
            f"Ingested raw {resolved_fmt} pattern "
            f"({len(project.spec['panels'])} panels, {len(project.spec.get('seams', []))} seams)"
        )
        entry = project.history.push(project.spec, label=label, command_kind="ingest_raw_pattern")
        return CommandResult(
            ok=True,
            command="ingest_raw_pattern",
            stage=2,
            summary=label,
            data={
                "format": resolved_fmt,
                "panel_ids": project.panel_ids(),
                "panel_count": len(project.spec["panels"]),
                "seam_count": len(project.spec.get("seams") or []),
                "heal_report": heal_report,
                "auto_seam_report": auto_seam_report,
            },
            state_hash=entry.state_hash,
        )

    def _cmd_import_avatar_obj(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        import hashlib

        obj_text = params.get("obj_text")
        if not isinstance(obj_text, str) or not obj_text.strip():
            raise ValueError("import_avatar_obj requires non-empty 'obj_text'.")
        auto_fit_bv = bool(params.get("auto_fit_bv", True))
        verts, tris = parse_obj_mesh(obj_text)
        if len(verts) < 3 or len(tris) < 1:
            raise ValueError(
                f"import_avatar_obj requires a valid Wavefront OBJ with at least 3 vertices and 1 face "
                f"(got {len(verts)} vertices, {len(tris)} faces)."
            )
        sha = hashlib.sha256(obj_text.encode("utf-8")).hexdigest()[:16]

        project.avatar_obj_text = obj_text
        stash = getattr(project, "_avatar_obj_stash", None)
        if not isinstance(stash, dict):
            stash = {}
            setattr(project, "_avatar_obj_stash", stash)
        stash[sha] = obj_text

        av = project.spec.setdefault("avatar", {})
        if not isinstance(av, dict):
            av = {}
            project.spec["avatar"] = av
        av["auto_fit_bv_from_mesh"] = auto_fit_bv
        av["custom_avatar_loaded"] = True
        av["custom_avatar_sha"] = sha
        av["custom_avatar_vertex_count"] = len(verts)
        av["custom_avatar_triangle_count"] = len(tris)

        project.last_drape = None
        project.active_stage = 1
        label = f"Imported custom OBJ avatar ({len(verts)} verts, {len(tris)} tris, auto_fit_bv={auto_fit_bv})"
        entry = project.history.push(project.spec, label=label, command_kind="import_avatar_obj")
        return CommandResult(
            ok=True,
            command="import_avatar_obj",
            stage=1,
            summary=label,
            data={
                "vertex_count": len(verts),
                "triangle_count": len(tris),
                "auto_fit_bv_from_mesh": auto_fit_bv,
                "avatar_sha": sha,
            },
            state_hash=entry.state_hash,
        )

    def _cmd_set_panel_sim_state(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        action = str(params.get("action") or "").strip().lower()
        valid_actions = {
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
        }
        if action not in valid_actions:
            raise ValueError(
                f"Unsupported set_panel_sim_state action '{action}'. Expected one of {sorted(valid_actions)}."
            )

        targets = _resolve_target_panels(project, params.get("panel_ids"), params.get("panel_id"))
        if not targets:
            raise ValueError("No panels matched for set_panel_sim_state.")
        target_ids = [str(p["id"]) for p in targets]
        target_set = set(target_ids)
        extra_data: dict[str, Any] = {}

        if action == "freeze":
            for p in targets:
                p["frozen"] = True
        elif action == "unfreeze":
            for p in targets:
                p["frozen"] = False
        elif action == "strengthen":
            scale = float(params.get("strengthen_scale", 4.0))
            if not math.isfinite(scale) or scale <= 0.0:
                raise ValueError("strengthen_scale must be finite and > 0.")
            for p in targets:
                p["strengthened"] = True
                p["strengthen_scale"] = scale
            extra_data["strengthen_scale"] = scale
        elif action == "unstrengthen":
            for p in targets:
                p["strengthened"] = False
        elif action == "solidify":
            strength = float(params.get("solidify_strength", 0.7))
            if not math.isfinite(strength) or not (0.0 <= strength <= 1.0):
                raise ValueError("solidify_strength must lie in [0.0, 1.0].")
            angle_strength = params.get("solidify_angle_strength")
            if angle_strength is not None:
                ang_val = float(angle_strength)
                if not math.isfinite(ang_val) or not (0.0 <= ang_val <= 1.0):
                    raise ValueError("solidify_angle_strength must lie in [0.0, 1.0].")
            else:
                ang_val = None
            for p in targets:
                p["solidify_strength"] = strength
                if ang_val is not None:
                    p["solidify_angle_strength"] = ang_val
            extra_data["solidify_strength"] = strength
        elif action == "press":
            pressed_seams: list[str] = []
            for seam in project.spec.get("seams") or []:
                if isinstance(seam, dict) and self._seam_touches_panels(seam, target_set):
                    seam["seam_line_type"] = "Turned"
                    seam["fold_angle_deg"] = 180.0
                    cur_fs = float(seam.get("fold_strength") or 0.0)
                    seam["fold_strength"] = max(cur_fs, 0.8)
                    pressed_seams.append(str(seam.get("id") or ""))
            extra_data["pressed_seam_ids"] = pressed_seams
            extra_data["pressed_seam_count"] = len(pressed_seams)
        elif action == "deactivate":
            deact_sew = bool(params.get("deactivate_sewing", True))
            for p in targets:
                p["deactivated"] = True
                p["deactivate_sewing"] = deact_sew
            extra_data["deactivate_sewing"] = deact_sew
        elif action == "activate":
            for p in targets:
                p["deactivated"] = False
        elif action == "shrinkage":
            sw_raw = params.get("shrinkage_warp")
            sf_raw = params.get("shrinkage_weft")
            if sw_raw is None and sf_raw is None:
                raise ValueError("shrinkage action requires 'shrinkage_warp' and/or 'shrinkage_weft'.")
            if sw_raw is not None:
                sw = float(sw_raw)
                if not math.isfinite(sw) or not (0.5 <= sw <= 1.5):
                    raise ValueError("shrinkage_warp must lie in [0.5, 1.5].")
            else:
                sw = None
            if sf_raw is not None:
                sf = float(sf_raw)
                if not math.isfinite(sf) or not (0.5 <= sf <= 1.5):
                    raise ValueError("shrinkage_weft must lie in [0.5, 1.5].")
            else:
                sf = None
            for p in targets:
                if sw is not None:
                    p["shrinkage_warp"] = sw
                if sf is not None:
                    p["shrinkage_weft"] = sf
            extra_data["shrinkage_warp"] = sw
            extra_data["shrinkage_weft"] = sf
        elif action == "thickness":
            if "thickness_mm" not in params or params["thickness_mm"] is None:
                raise ValueError("thickness action requires 'thickness_mm'.")
            t_mm = float(params["thickness_mm"])
            if not math.isfinite(t_mm) or t_mm <= 0.0:
                raise ValueError("thickness_mm must be finite and > 0.")
            for p in targets:
                p["thickness_mm"] = t_mm
            extra_data["thickness_mm"] = t_mm

        project.last_drape = None
        project.active_stage = 5
        label = f"Set panel sim state '{action}' on {len(target_ids)} panel(s)"
        entry = project.history.push(project.spec, label=label, command_kind="set_panel_sim_state")
        return CommandResult(
            ok=True,
            command="set_panel_sim_state",
            stage=5,
            summary=label,
            data={"action": action, "panel_ids": target_ids, **extra_data},
            state_hash=entry.state_hash,
        )

    def _cmd_manage_pin(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        op = str(params.get("op") or "add").strip().lower()
        if op not in {"add", "remove", "clear", "move_group"}:
            raise ValueError(f"Unsupported manage_pin op '{op}'. Expected add|remove|clear|move_group.")

        pins = project.spec.setdefault("pins", [])
        detail: dict[str, Any] = {"op": op}

        if op == "add":
            panel_id = str(params.get("panel_id") or "")
            if not panel_id:
                raise ValueError("manage_pin(add) requires 'panel_id'.")
            _ = project.get_panel(panel_id)
            uv = self._validate_finite_vec(params.get("uv"), 2, "uv")
            target_xyz = (
                self._validate_finite_vec(params["target_xyz"], 3, "target_xyz")
                if params.get("target_xyz") is not None
                else None
            )
            stiffness = float(params.get("stiffness", 10_000.0))
            if not math.isfinite(stiffness) or stiffness <= 0.0:
                raise ValueError("pin stiffness must be finite and > 0.")
            pin_id = str(params.get("pin_id") or params.get("id") or f"pin_{len(pins) + 1}")
            group = str(params.get("group") or "default")
            pin_obj = {
                "id": pin_id,
                "group": group,
                "panel_id": panel_id,
                "uv": uv,
                "target_xyz": target_xyz,
                "stiffness": stiffness,
                "enabled": bool(params.get("enabled", True)),
            }
            pins[:] = [p for p in pins if p.get("id") != pin_id]
            pins.append(pin_obj)
            detail["pin"] = pin_obj
            label = f"Add pin '{pin_id}' on panel '{panel_id}' (group={group})"
        elif op == "remove":
            pin_id = str(params.get("pin_id") or params.get("id") or "")
            group = params.get("group")
            before = len(pins)
            if pin_id:
                pins[:] = [p for p in pins if p.get("id") != pin_id]
                if len(pins) == before:
                    raise KeyError(f"Pin '{pin_id}' not found.")
                detail["removed_pin_id"] = pin_id
                label = f"Remove pin '{pin_id}'"
            elif group is not None:
                grp = str(group)
                pins[:] = [p for p in pins if str(p.get("group") or "") != grp]
                if len(pins) == before:
                    raise KeyError(f"No pins found in group '{grp}'.")
                detail["removed_group"] = grp
                label = f"Remove pins in group '{grp}'"
            else:
                raise ValueError("manage_pin(remove) requires 'pin_id' or 'group'.")
        elif op == "clear":
            group = params.get("group")
            if group is not None and str(group) != "*":
                grp = str(group)
                before = len(pins)
                pins[:] = [p for p in pins if str(p.get("group") or "") != grp]
                detail["cleared_count"] = before - len(pins)
                label = f"Clear {before - len(pins)} pin(s) in group '{grp}'"
            else:
                cleared = len(pins)
                pins.clear()
                detail["cleared_count"] = cleared
                label = f"Clear all {cleared} pin(s)"
        else:  # move_group
            group = str(params.get("group") or "default")
            delta_raw = params.get("delta_xyz")
            target_raw = params.get("target_xyz")
            if delta_raw is None and target_raw is None:
                raise ValueError("manage_pin(move_group) requires 'delta_xyz' or 'target_xyz'.")
            delta = self._validate_finite_vec(delta_raw, 3, "delta_xyz") if delta_raw is not None else None
            target = self._validate_finite_vec(target_raw, 3, "target_xyz") if target_raw is not None else None
            moved_ids: list[str] = []
            for p in pins:
                if group == "*" or str(p.get("group") or "") == group:
                    if target is not None:
                        p["target_xyz"] = list(target)
                    elif delta is not None:
                        base = p.get("target_xyz")
                        if isinstance(base, (list, tuple)) and len(base) == 3:
                            p["target_xyz"] = [
                                float(base[0]) + delta[0],
                                float(base[1]) + delta[1],
                                float(base[2]) + delta[2],
                            ]
                        else:
                            p["target_xyz"] = list(delta)
                    moved_ids.append(str(p.get("id") or ""))
            if not moved_ids:
                raise KeyError(f"No pins found in group '{group}'.")
            detail["group"] = group
            detail["moved_pin_ids"] = moved_ids
            label = f"Move {len(moved_ids)} pin(s) in group '{group}'"

        detail["pin_count"] = len(pins)
        project.last_drape = None
        project.active_stage = 5
        entry = project.history.push(project.spec, label=label, command_kind="manage_pin")
        return CommandResult(
            ok=True,
            command="manage_pin",
            stage=5,
            summary=label,
            data=detail,
            state_hash=entry.state_hash,
        )

    def _cmd_manage_tack(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        op = str(params.get("op") or "add").strip().lower()
        if op not in {"add", "remove", "clear"}:
            raise ValueError(f"Unsupported manage_tack op '{op}'. Expected add|remove|clear.")

        tacks = project.spec.setdefault("tacks", [])
        detail: dict[str, Any] = {"op": op}

        if op == "add":
            kind = str(params.get("kind") or "panel_to_panel").strip().lower()
            if kind not in {"panel_to_panel", "panel_to_avatar"}:
                raise ValueError(f"Unsupported tack kind '{kind}'. Expected panel_to_panel|panel_to_avatar.")
            panel_a = str(params.get("panel_a") or "")
            if not panel_a:
                raise ValueError("manage_tack(add) requires 'panel_a'.")
            _ = project.get_panel(panel_a)
            uv_a = self._validate_finite_vec(params.get("uv_a"), 2, "uv_a")
            rest_length_mm = float(params.get("rest_length_mm", 0.0))
            if not math.isfinite(rest_length_mm) or rest_length_mm < 0.0:
                raise ValueError("rest_length_mm must be finite and >= 0.")
            stiffness = float(params.get("stiffness", 8_000.0))
            if not math.isfinite(stiffness) or stiffness <= 0.0:
                raise ValueError("tack stiffness must be finite and > 0.")

            panel_b: str | None = None
            uv_b: list[float] | None = None
            avatar_xyz: list[float] | None = None
            if kind == "panel_to_panel":
                panel_b = str(params.get("panel_b") or "")
                if not panel_b:
                    raise ValueError("panel_to_panel tack requires 'panel_b'.")
                _ = project.get_panel(panel_b)
                uv_b = self._validate_finite_vec(params.get("uv_b"), 2, "uv_b")
            else:
                avatar_xyz = self._validate_finite_vec(params.get("avatar_xyz"), 3, "avatar_xyz")

            tack_id = str(params.get("tack_id") or params.get("id") or f"tack_{len(tacks) + 1}")
            tack_obj = {
                "id": tack_id,
                "kind": kind,
                "panel_a": panel_a,
                "uv_a": uv_a,
                "panel_b": panel_b,
                "uv_b": uv_b,
                "avatar_xyz": avatar_xyz,
                "rest_length_mm": rest_length_mm,
                "stiffness": stiffness,
                "enabled": bool(params.get("enabled", True)),
            }
            tacks[:] = [t for t in tacks if t.get("id") != tack_id]
            tacks.append(tack_obj)
            detail["tack"] = tack_obj
            label = f"Add {kind} tack '{tack_id}' on '{panel_a}'"
        elif op == "remove":
            tack_id = str(params.get("tack_id") or params.get("id") or "")
            if not tack_id:
                raise ValueError("manage_tack(remove) requires 'tack_id'.")
            before = len(tacks)
            tacks[:] = [t for t in tacks if t.get("id") != tack_id]
            if len(tacks) == before:
                raise KeyError(f"Tack '{tack_id}' not found.")
            detail["removed_tack_id"] = tack_id
            label = f"Remove tack '{tack_id}'"
        else:
            cleared = len(tacks)
            tacks.clear()
            detail["cleared_count"] = cleared
            label = f"Clear all {cleared} tack(s)"

        detail["tack_count"] = len(tacks)
        project.last_drape = None
        project.active_stage = 5
        entry = project.history.push(project.spec, label=label, command_kind="manage_tack")
        return CommandResult(
            ok=True,
            command="manage_tack",
            stage=5,
            summary=label,
            data=detail,
            state_hash=entry.state_hash,
        )

    def _cmd_manage_zipper(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        op = str(params.get("op") or "add").strip().lower()
        if op not in {"add", "set_open", "remove"}:
            raise ValueError(f"Unsupported manage_zipper op '{op}'. Expected add|set_open|remove.")

        zippers = project.spec.setdefault("zippers", [])
        detail: dict[str, Any] = {"op": op}

        if op == "add":
            panel_a = str(params.get("panel_a") or "")
            edge_a = str(params.get("edge_a") or "")
            panel_b = str(params.get("panel_b") or "")
            edge_b = str(params.get("edge_b") or "")
            if not (panel_a and edge_a and panel_b and edge_b):
                raise ValueError("manage_zipper(add) requires 'panel_a', 'edge_a', 'panel_b', 'edge_b'.")
            _ = project.get_panel(panel_a)
            _ = project.get_panel(panel_b)
            open_ratio = float(params.get("open_ratio", 0.0))
            if not math.isfinite(open_ratio) or not (0.0 <= open_ratio <= 1.0):
                raise ValueError("zipper open_ratio must lie in [0.0, 1.0].")
            tape_width_mm = float(params.get("tape_width_mm", 10.0))
            teeth_gauge_mm = float(params.get("teeth_gauge_mm", 3.0))
            if not math.isfinite(tape_width_mm) or tape_width_mm <= 0.0:
                raise ValueError("tape_width_mm must be finite and > 0.")
            if not math.isfinite(teeth_gauge_mm) or teeth_gauge_mm <= 0.0:
                raise ValueError("teeth_gauge_mm must be finite and > 0.")
            zipper_id = str(params.get("zipper_id") or params.get("id") or f"zipper_{len(zippers) + 1}")
            z_obj = {
                "id": zipper_id,
                "panel_a": panel_a,
                "edge_a": edge_a,
                "panel_b": panel_b,
                "edge_b": edge_b,
                "open_ratio": open_ratio,
                "tape_width_mm": tape_width_mm,
                "teeth_gauge_mm": teeth_gauge_mm,
                "slider_style": str(params.get("slider_style") or "standard"),
                "reverse": bool(params.get("reverse", False)),
            }
            zippers[:] = [z for z in zippers if z.get("id") != zipper_id]
            zippers.append(z_obj)
            detail["zipper"] = z_obj
            label = f"Add zipper '{zipper_id}' ({panel_a}:{edge_a} <-> {panel_b}:{edge_b}, open={open_ratio:.2f})"
        elif op == "set_open":
            zipper_id = str(params.get("zipper_id") or params.get("id") or "")
            if not zipper_id:
                raise ValueError("manage_zipper(set_open) requires 'zipper_id'.")
            if "open_ratio" not in params or params["open_ratio"] is None:
                raise ValueError("manage_zipper(set_open) requires 'open_ratio'.")
            open_ratio = float(params["open_ratio"])
            if not math.isfinite(open_ratio) or not (0.0 <= open_ratio <= 1.0):
                raise ValueError("zipper open_ratio must lie in [0.0, 1.0].")
            target_z = next((z for z in zippers if z.get("id") == zipper_id), None)
            if target_z is None:
                raise KeyError(f"Zipper '{zipper_id}' not found.")
            target_z["open_ratio"] = open_ratio
            detail["zipper"] = copy.deepcopy(target_z)
            label = f"Set zipper '{zipper_id}' open_ratio={open_ratio:.2f}"
        else:
            zipper_id = str(params.get("zipper_id") or params.get("id") or "")
            if not zipper_id:
                raise ValueError("manage_zipper(remove) requires 'zipper_id'.")
            before = len(zippers)
            zippers[:] = [z for z in zippers if z.get("id") != zipper_id]
            if len(zippers) == before:
                raise KeyError(f"Zipper '{zipper_id}' not found.")
            detail["removed_zipper_id"] = zipper_id
            label = f"Remove zipper '{zipper_id}'"

        detail["zipper_count"] = len(zippers)
        project.last_drape = None
        project.active_stage = 4
        entry = project.history.push(project.spec, label=label, command_kind="manage_zipper")
        return CommandResult(
            ok=True,
            command="manage_zipper",
            stage=4,
            summary=label,
            data=detail,
            state_hash=entry.state_hash,
        )

    def _cmd_manage_topstitch(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        op = str(params.get("op") or "add").strip().lower()
        if op not in {"add", "remove", "clear"}:
            raise ValueError(f"Unsupported manage_topstitch op '{op}'. Expected add|remove|clear.")

        topstitches = project.spec.setdefault("topstitches", [])
        detail: dict[str, Any] = {"op": op}

        if op == "add":
            panel_id = str(params.get("panel_id") or "")
            edge_name = str(params.get("edge_name") or "")
            if not panel_id or not edge_name:
                raise ValueError("manage_topstitch(add) requires 'panel_id' and 'edge_name'.")
            panel = project.get_panel(panel_id)
            offset_mm = float(params.get("offset_mm", 3.0))
            stitch_length_mm = float(params.get("stitch_length_mm", 3.0))
            rows = int(params.get("rows", 1))
            row_spacing_mm = float(params.get("row_spacing_mm", 5.0))
            color_hex = str(params.get("color_hex") or "#222222")
            if not math.isfinite(offset_mm) or offset_mm < 0.0:
                raise ValueError("offset_mm must be finite and >= 0.")
            if not math.isfinite(stitch_length_mm) or stitch_length_mm <= 0.0:
                raise ValueError("stitch_length_mm must be finite and > 0.")
            if rows < 1:
                raise ValueError("rows must be >= 1.")
            if not math.isfinite(row_spacing_mm) or row_spacing_mm < 0.0:
                raise ValueError("row_spacing_mm must be finite and >= 0.")
            ts_id = str(params.get("topstitch_id") or params.get("id") or f"topstitch_{len(topstitches) + 1}")
            ts_obj = {
                "id": ts_id,
                "panel_id": panel_id,
                "edge_name": edge_name,
                "offset_mm": offset_mm,
                "stitch_length_mm": stitch_length_mm,
                "rows": rows,
                "row_spacing_mm": row_spacing_mm,
                "color_hex": color_hex,
            }
            poly_res = topstitch_polylines(panel, ts_obj)
            topstitches[:] = [t for t in topstitches if t.get("id") != ts_id]
            topstitches.append(ts_obj)
            detail["topstitch"] = ts_obj
            detail["polylines"] = poly_res.get("polylines") or []
            label = f"Add topstitch '{ts_id}' on {panel_id}:{edge_name} ({rows} row(s))"
        elif op == "remove":
            ts_id = str(params.get("topstitch_id") or params.get("id") or "")
            if not ts_id:
                raise ValueError("manage_topstitch(remove) requires 'topstitch_id'.")
            before = len(topstitches)
            topstitches[:] = [t for t in topstitches if t.get("id") != ts_id]
            if len(topstitches) == before:
                raise KeyError(f"Topstitch '{ts_id}' not found.")
            detail["removed_topstitch_id"] = ts_id
            label = f"Remove topstitch '{ts_id}'"
        else:
            cleared = len(topstitches)
            topstitches.clear()
            detail["cleared_count"] = cleared
            label = f"Clear all {cleared} topstitch(es)"

        detail["topstitch_count"] = len(topstitches)
        project.active_stage = 4
        entry = project.history.push(project.spec, label=label, command_kind="manage_topstitch")
        return CommandResult(
            ok=True,
            command="manage_topstitch",
            stage=4,
            summary=label,
            data=detail,
            state_hash=entry.state_hash,
        )

    def _cmd_manage_puckering(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        op = str(params.get("op") or "add").strip().lower()
        if op not in {"add", "remove", "clear"}:
            raise ValueError(f"Unsupported manage_puckering op '{op}'. Expected add|remove|clear.")

        puckerings = project.spec.setdefault("puckerings", [])
        detail: dict[str, Any] = {"op": op}

        if op == "add":
            seam_id = str(params.get("seam_id") or "")
            if not seam_id:
                raise ValueError("manage_puckering(add) requires 'seam_id'.")
            amplitude_mm = float(params.get("amplitude_mm", 2.5))
            wavelength_mm = float(params.get("wavelength_mm", 18.0))
            width_mm = float(params.get("width_mm", 12.0))
            if not math.isfinite(amplitude_mm) or amplitude_mm < 0.0:
                raise ValueError("amplitude_mm must be finite and >= 0.")
            if not math.isfinite(wavelength_mm) or wavelength_mm <= 0.0:
                raise ValueError("wavelength_mm must be finite and > 0.")
            if not math.isfinite(width_mm) or width_mm <= 0.0:
                raise ValueError("width_mm must be finite and > 0.")
            pk_id = str(params.get("puckering_id") or params.get("id") or f"puckering_{len(puckerings) + 1}")
            pk_obj = {
                "id": pk_id,
                "seam_id": seam_id,
                "amplitude_mm": amplitude_mm,
                "wavelength_mm": wavelength_mm,
                "width_mm": width_mm,
            }
            puckerings[:] = [p for p in puckerings if p.get("id") != pk_id]
            puckerings.append(pk_obj)
            detail["puckering"] = pk_obj
            label = f"Add puckering '{pk_id}' on seam '{seam_id}'"
        elif op == "remove":
            pk_id = str(params.get("puckering_id") or params.get("id") or "")
            if not pk_id:
                raise ValueError("manage_puckering(remove) requires 'puckering_id'.")
            before = len(puckerings)
            puckerings[:] = [p for p in puckerings if p.get("id") != pk_id]
            if len(puckerings) == before:
                raise KeyError(f"Puckering '{pk_id}' not found.")
            detail["removed_puckering_id"] = pk_id
            label = f"Remove puckering '{pk_id}'"
        else:
            cleared = len(puckerings)
            puckerings.clear()
            detail["cleared_count"] = cleared
            label = f"Clear all {cleared} puckering(s)"

        detail["puckering_count"] = len(puckerings)
        project.last_drape = None
        project.active_stage = 4
        entry = project.history.push(project.spec, label=label, command_kind="manage_puckering")
        return CommandResult(
            ok=True,
            command="manage_puckering",
            stage=4,
            summary=label,
            data=detail,
            state_hash=entry.state_hash,
        )

    def _cmd_manage_seam_tape(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        op = str(params.get("op") or "add").strip().lower()
        if op not in {"add", "remove", "clear"}:
            raise ValueError(f"Unsupported manage_seam_tape op '{op}'. Expected add|remove|clear.")

        tapes = project.spec.setdefault("seam_tapes", [])
        detail: dict[str, Any] = {"op": op}

        if op == "add":
            panel_id = str(params.get("panel_id") or "")
            edge_name = str(params.get("edge_name") or "")
            if not panel_id or not edge_name:
                raise ValueError("manage_seam_tape(add) requires 'panel_id' and 'edge_name'.")
            _ = project.get_panel(panel_id)
            stretch_scale = float(params.get("stretch_scale", 1.0))
            width_mm = float(params.get("width_mm", 10.0))
            if not math.isfinite(stretch_scale) or not (0.5 <= stretch_scale <= 1.5):
                raise ValueError("stretch_scale must lie in [0.5, 1.5].")
            if not math.isfinite(width_mm) or width_mm <= 0.0:
                raise ValueError("width_mm must be finite and > 0.")
            tape_id = str(params.get("tape_id") or params.get("id") or f"seam_tape_{len(tapes) + 1}")
            tape_obj = {
                "id": tape_id,
                "panel_id": panel_id,
                "edge_name": edge_name,
                "stretch_scale": stretch_scale,
                "width_mm": width_mm,
            }
            tapes[:] = [t for t in tapes if t.get("id") != tape_id]
            tapes.append(tape_obj)
            detail["seam_tape"] = tape_obj
            label = f"Add seam tape '{tape_id}' on {panel_id}:{edge_name}"
        elif op == "remove":
            tape_id = str(params.get("tape_id") or params.get("id") or "")
            if not tape_id:
                raise ValueError("manage_seam_tape(remove) requires 'tape_id'.")
            before = len(tapes)
            tapes[:] = [t for t in tapes if t.get("id") != tape_id]
            if len(tapes) == before:
                raise KeyError(f"Seam tape '{tape_id}' not found.")
            detail["removed_tape_id"] = tape_id
            label = f"Remove seam tape '{tape_id}'"
        else:
            cleared = len(tapes)
            tapes.clear()
            detail["cleared_count"] = cleared
            label = f"Clear all {cleared} seam tape(s)"

        detail["seam_tape_count"] = len(tapes)
        project.last_drape = None
        project.active_stage = 4
        entry = project.history.push(project.spec, label=label, command_kind="manage_seam_tape")
        return CommandResult(
            ok=True,
            command="manage_seam_tape",
            stage=4,
            summary=label,
            data=detail,
            state_hash=entry.state_hash,
        )

    def _cmd_manage_steam_zone(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        op = str(params.get("op") or "add").strip().lower()
        if op not in {"add", "remove", "clear"}:
            raise ValueError(f"Unsupported manage_steam_zone op '{op}'. Expected add|remove|clear.")

        zones = project.spec.setdefault("steam_zones", [])
        detail: dict[str, Any] = {"op": op}

        if op == "add":
            panel_id = str(params.get("panel_id") or "")
            if not panel_id:
                raise ValueError("manage_steam_zone(add) requires 'panel_id'.")
            _ = project.get_panel(panel_id)
            center_uv = self._validate_finite_vec(params.get("center_uv"), 2, "center_uv")
            radius_mm = float(params.get("radius_mm", 50.0))
            shrinkage = float(params.get("shrinkage", 0.92))
            hardness = float(params.get("hardness", 0.5))
            if not math.isfinite(radius_mm) or radius_mm <= 0.0:
                raise ValueError("radius_mm must be finite and > 0.")
            if not math.isfinite(shrinkage) or not (0.5 <= shrinkage <= 1.5):
                raise ValueError("shrinkage must lie in [0.5, 1.5].")
            if not math.isfinite(hardness) or not (0.0 <= hardness <= 1.0):
                raise ValueError("hardness must lie in [0.0, 1.0].")
            zone_id = str(params.get("zone_id") or params.get("id") or f"steam_zone_{len(zones) + 1}")
            zone_obj = {
                "id": zone_id,
                "panel_id": panel_id,
                "center_uv": center_uv,
                "radius_mm": radius_mm,
                "shrinkage": shrinkage,
                "hardness": hardness,
            }
            zones[:] = [z for z in zones if z.get("id") != zone_id]
            zones.append(zone_obj)
            detail["steam_zone"] = zone_obj
            label = f"Add steam zone '{zone_id}' on '{panel_id}' (shrinkage={shrinkage:.2f})"
        elif op == "remove":
            zone_id = str(params.get("zone_id") or params.get("id") or "")
            if not zone_id:
                raise ValueError("manage_steam_zone(remove) requires 'zone_id'.")
            before = len(zones)
            zones[:] = [z for z in zones if z.get("id") != zone_id]
            if len(zones) == before:
                raise KeyError(f"Steam zone '{zone_id}' not found.")
            detail["removed_zone_id"] = zone_id
            label = f"Remove steam zone '{zone_id}'"
        else:
            cleared = len(zones)
            zones.clear()
            detail["cleared_count"] = cleared
            label = f"Clear all {cleared} steam zone(s)"

        detail["steam_zone_count"] = len(zones)
        project.last_drape = None
        project.active_stage = 5
        entry = project.history.push(project.spec, label=label, command_kind="manage_steam_zone")
        return CommandResult(
            ok=True,
            command="manage_steam_zone",
            stage=5,
            summary=label,
            data=detail,
            state_hash=entry.state_hash,
        )

    def _cmd_set_internal_fold(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        panel_id = str(params.get("panel_id") or "")
        if not panel_id:
            raise ValueError("set_internal_fold requires 'panel_id'.")
        panel = project.get_panel(panel_id)
        lines = panel.get("internal_lines") or []
        if not lines:
            raise ValueError(f"Panel '{panel_id}' has no internal_lines.")

        line_name = params.get("line_name")
        line_index = params.get("line_index")
        target_line: dict[str, Any] | None = None
        target_idx: int = -1

        if line_name is not None and str(line_name).strip():
            lname = str(line_name).strip()
            for idx, ln in enumerate(lines):
                if str(ln.get("id") or "") == lname or str(ln.get("name") or "") == lname:
                    target_line = ln
                    target_idx = idx
                    break
            if target_line is None:
                raise KeyError(f"Internal line '{lname}' not found on panel '{panel_id}'.")
        elif line_index is not None:
            idx = int(line_index)
            if idx < 0 or idx >= len(lines):
                raise IndexError(f"Internal line index {idx} out of range (0..{len(lines) - 1}).")
            target_line = lines[idx]
            target_idx = idx
        else:
            raise ValueError("set_internal_fold requires 'line_name' or 'line_index'.")

        fold_angle_deg = float(params.get("fold_angle_deg", 180.0))
        fold_strength = float(params.get("fold_strength", 5.0))
        if not math.isfinite(fold_angle_deg) or not (0.0 <= fold_angle_deg <= 360.0):
            raise ValueError("fold_angle_deg must lie in [0.0, 360.0].")
        if not math.isfinite(fold_strength) or not (0.0 <= fold_strength <= 100.0):
            raise ValueError("fold_strength must lie in [0.0, 100.0].")

        target_line["fold_angle_deg"] = fold_angle_deg
        target_line["fold_strength"] = fold_strength

        project.last_drape = None
        project.active_stage = 3
        resolved_name = str(target_line.get("id") or target_line.get("name") or f"index_{target_idx}")
        label = (
            f"Set internal fold on {panel_id}:{resolved_name} "
            f"(angle={fold_angle_deg:.1f}deg, strength={fold_strength:.2f})"
        )
        entry = project.history.push(project.spec, label=label, command_kind="set_internal_fold")
        return CommandResult(
            ok=True,
            command="set_internal_fold",
            stage=3,
            summary=label,
            data={
                "panel_id": panel_id,
                "line_name": resolved_name,
                "line_index": target_idx,
                "fold_angle_deg": fold_angle_deg,
                "fold_strength": fold_strength,
            },
            state_hash=entry.state_hash,
        )

    def _cmd_layer_clone(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        panel_id = str(params.get("panel_id") or "")
        if not panel_id:
            raise ValueError("layer_clone requires 'panel_id'.")
        panel = project.get_panel(panel_id)
        direction = str(params.get("direction") or "over").strip().lower()
        if direction not in {"under", "over"}:
            raise ValueError(f"Unsupported layer_clone direction '{direction}'. Expected 'under' or 'over'.")

        requested_new_id = str(params.get("new_panel_id") or "").strip()
        existing_ids = set(project.panel_ids())
        if requested_new_id and requested_new_id in existing_ids:
            raise ValueError(f"Panel ID '{requested_new_id}' already exists.")

        raw_cloned = layer_clone_panel(panel, offset_direction=direction, new_id=requested_new_id)
        cloned = copy.deepcopy(raw_cloned.get("panel") if isinstance(raw_cloned, dict) and "panel" in raw_cloned else raw_cloned)
        if not isinstance(cloned, dict) or not cloned.get("id"):
            raise RuntimeError("Rust layer_clone_panel returned an invalid panel object.")

        base_cid = str(cloned["id"])
        cid = base_cid
        suffix = 2
        while cid in existing_ids:
            cid = f"{base_cid}_{suffix}"
            suffix += 1
        cloned["id"] = cid

        project.spec["panels"].append(cloned)

        sew_perimeter = bool(params.get("sew_perimeter", True))
        added_seams: list[str] = []
        if sew_perimeter:
            seams = project.spec.setdefault("seams", [])
            src_edges = [str(e.get("name") or "") for e in (panel.get("named_edges") or []) if e.get("name")]
            dst_edges = {str(e.get("name") or "") for e in (cloned.get("named_edges") or []) if e.get("name")}
            existing_seam_ids = {str(s.get("id") or "") for s in seams}
            for ename in src_edges:
                if ename not in dst_edges:
                    continue
                sid = f"sew_{panel_id}_{cid}_{ename}"
                idx = 2
                while sid in existing_seam_ids:
                    sid = f"sew_{panel_id}_{cid}_{ename}_{idx}"
                    idx += 1
                existing_seam_ids.add(sid)
                seams.append(
                    {
                        "id": sid,
                        "side_m": [{"panel": panel_id, "edge": ename}],
                        "side_n": [{"panel": cid, "edge": ename}],
                        "seam_type": "flat",
                        "reverse": "forward",
                    }
                )
                added_seams.append(sid)

        project.last_drape = None
        project.active_stage = 3
        label = f"Layer clone '{panel_id}' {direction} -> '{cid}' (layer={cloned.get('layer')}, seams={len(added_seams)})"
        entry = project.history.push(project.spec, label=label, command_kind="layer_clone")
        return CommandResult(
            ok=True,
            command="layer_clone",
            stage=3,
            summary=label,
            data={
                "source_panel_id": panel_id,
                "cloned_panel_id": cid,
                "direction": direction,
                "layer": int(cloned.get("layer", 0)),
                "perimeter_seams_added": added_seams,
            },
            state_hash=entry.state_hash,
        )

    def _cmd_auto_sew(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        length_tol_pct = float(params.get("length_tol_pct", 0.15))
        if not math.isfinite(length_tol_pct) or length_tol_pct <= 0.0:
            raise ValueError("length_tol_pct must be finite and > 0.")
        replace_existing = bool(params.get("replace_existing", False))

        panels = project.spec.get("panels") or []
        inferred = auto_infer_seams(panels, length_tol_pct=length_tol_pct)
        inferred_seams = copy.deepcopy(list(inferred.get("seams") or []))
        auto_report = inferred.get("report")

        if replace_existing:
            project.spec["seams"] = inferred_seams
            added_count = len(inferred_seams)
        else:
            existing_seams = project.spec.setdefault("seams", [])
            existing_keys = {
                k for k in (self._seam_edge_pair_key(s) for s in existing_seams) if k is not None
            }
            existing_ids = {str(s.get("id") or "") for s in existing_seams}
            added_count = 0
            for s in inferred_seams:
                k = self._seam_edge_pair_key(s)
                if k is not None and k in existing_keys:
                    continue
                sid = str(s.get("id") or f"auto_seam_{len(existing_seams) + 1}")
                suffix = 2
                while sid in existing_ids:
                    sid = f"{s.get('id', 'auto_seam')}_{suffix}"
                    suffix += 1
                s["id"] = sid
                existing_ids.add(sid)
                if k is not None:
                    existing_keys.add(k)
                existing_seams.append(s)
                added_count += 1

        norm_seams = _normalize_seams_for_rust(project.spec.get("seams") or [])
        check_res = check_sewing_lengths(panels, norm_seams, threshold_mm=25.4)
        alerts = list(check_res.get("alerts") or []) if isinstance(check_res, dict) else []

        project.last_drape = None
        project.active_stage = 4
        label = (
            f"Auto-sew inferred {len(inferred_seams)} seam(s) "
            f"(added={added_count}, total={len(project.spec.get('seams') or [])}, alerts={len(alerts)})"
        )
        entry = project.history.push(project.spec, label=label, command_kind="auto_sew")
        return CommandResult(
            ok=True,
            command="auto_sew",
            stage=4,
            summary=label,
            data={
                "inferred_count": len(inferred_seams),
                "added_count": added_count,
                "total_seams": len(project.spec.get("seams") or []),
                "replace_existing": replace_existing,
                "auto_seam_report": auto_report,
                "seam_length_alerts": alerts,
                "sewing_length_alerts": alerts,
            },
            state_hash=entry.state_hash,
        )

    def _cmd_pack_uvs(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        margin = float(params.get("margin", 0.015))
        if not math.isfinite(margin) or margin < 0.0 or margin >= 0.45:
            raise ValueError("margin must lie in [0.0, 0.45).")
        pack_res = pack_project_uvs(project, margin=margin)
        label = (
            f"Packed {len(pack_res.get('panel_uvs') or [])} panel UVs into [0,1]^2 "
            f"(utilization={float(pack_res.get('utilization', 0.0)) * 100.0:.1f}%)"
        )
        return CommandResult(
            ok=True,
            command="pack_uvs",
            stage=7,
            summary=label,
            data=pack_res,
            state_hash=project.state_hash(),
        )

    def _cmd_export_3d_asset(self, project: GarmentProject, params: dict[str, Any]) -> CommandResult:
        fmt = str(params.get("format") or "").strip().lower().lstrip(".")
        if fmt not in {"obj_thin", "obj_thick", "usda", "uv_svg"}:
            raise ValueError(
                f"Unsupported export_3d_asset format '{fmt}'. Expected obj_thin|obj_thick|usda|uv_svg."
            )
        include_strain_colors = bool(params.get("include_strain_colors", True))
        thickness_raw = params.get("thickness_mm")
        thickness_mm = float(thickness_raw) if thickness_raw is not None else None
        if thickness_mm is not None and (not math.isfinite(thickness_mm) or thickness_mm <= 0.0):
            raise ValueError("thickness_mm must be finite and > 0.")
        margin = float(params.get("margin", 0.015))
        thick_flag = bool(params.get("thick", False))

        if fmt == "obj_thin":
            content = export_obj_thin(project, include_packed_uvs=True, margin=margin)
        elif fmt == "obj_thick":
            content = export_obj_thick(
                project,
                thickness_mm=thickness_mm,
                include_packed_uvs=True,
                margin=margin,
            )
        elif fmt == "usda":
            content = export_openusd_usda(
                project,
                thick=thick_flag,
                thickness_mm=thickness_mm,
                include_strain_colors=include_strain_colors,
                margin=margin,
            )
        else:
            content = export_uv_svg(project, margin=margin)

        out_path_str: str | None = None
        if params.get("output_path"):
            out_path = Path(str(params["output_path"]))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(content, encoding="utf-8")
            out_path_str = str(out_path)

        project.active_stage = 7
        n_bytes = len(content.encode("utf-8"))
        label = f"Exported 3D asset '{fmt}' ({n_bytes} bytes)"
        return CommandResult(
            ok=True,
            command="export_3d_asset",
            stage=7,
            summary=label,
            data={
                "format": fmt,
                "bytes": n_bytes,
                "output_path": out_path_str,
                "content": content,
            },
            state_hash=project.state_hash(),
        )


__all__ = [
    "CommandResult",
    "CommandBus",
    "SUPPORTED_COMMAND_TYPES",
    "SUPPORTED_EDIT_PANEL_OPS",
]

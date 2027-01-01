"""TailorCraft-Harness v1 stateful agent environment (v0.3.0: 100% FFI/Schema parity, auto seam remap, B-Rep, AVBD-Schur-PAA & Adjoint)."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..blocks import (
    build_procedural_avatar,
    build_tailored_jacket_shirt_benchmark,
    build_trousers_shirred_blouse_benchmark,
    draft_bodice_back,
    draft_bodice_front,
    draft_pleated_skirt_panel,
    grade_garment,
    wearability_check,
)
from ..fabrics import FabricLibrary
from ..native import (
    add_edge_dart,
    add_internal_dart_native,
    add_notch,
    compute_cut_loop,
    convert_line_to_hole,
    create_solver_session,
    cut_and_sew,
    cut_by_polyline,
    export_rul,
    grade_pointwise,
    import_rul,
    inspect_mesh_quality,
    merge_panels,
    pattern_op,
    promote_to_brep,
    propagate_symmetry,
    remap_topology_after_edit,
    rotate_dart,
    set_edge_seam_allowance,
    slash_and_spread,
    sync_seam_anchors_from_notches,
    tessellate_brep,
    trace_internal_shape,
    unfold_panel,
    walk_pattern,
)
from ..pipeline import build_pipeline_request, execute_garment_pipeline, validate_garment_spec_v2
from .schema import validate_action
from .som_renderer import render_som_diagnostic_sheet
from .verifier import verify_garment_state

# Canonical set of all edit_panel ops implemented by TailorCraftEnv (used for programmatic 1:1 parity audit)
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


class TailorCraftEnv:
    """Bounded 8-tool agent harness over Rust 2024 garment engine (v0.3.0 full parity)."""

    def __init__(self, work_dir: str | Path | None = None) -> None:
        self.work_dir = Path(work_dir) if work_dir else Path("/tmp/tailorcraft_harness")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.fabrics = FabricLibrary()
        self.spec: dict[str, Any] | None = None
        self.avatar_verts: list[list[float]] | None = None
        self.avatar_tris: list[list[int]] | None = None
        self.last_pipeline_out: dict[str, Any] | None = None
        self.last_verification: dict[str, Any] | None = None
        self.snapshots: dict[str, dict[str, Any]] = {}
        self.history: list[dict[str, Any]] = []

    def state_hash(self) -> str:
        """Deterministic SHA-256 hash of canonical JSON state (for bit-exact rollback verification)."""
        canonical = json.dumps(
            {"spec": self.spec, "verification": self.last_verification},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def _require_spec(self) -> dict[str, Any]:
        if self.spec is None:
            raise RuntimeError("No active garment spec. Call `draft_garment` first.")
        return self.spec

    def _find_panel(self, panel_id: str) -> dict[str, Any]:
        spec = self._require_spec()
        for p in spec["panels"]:
            if p["id"] == panel_id:
                return p
        raise KeyError(f"Panel '{panel_id}' not found. Available: {[p['id'] for p in spec['panels']]}")

    def _replace_panel(self, panel_id: str, new_panel: dict[str, Any]) -> None:
        spec = self._require_spec()
        for idx, p in enumerate(spec["panels"]):
            if p["id"] == panel_id:
                spec["panels"][idx] = new_panel
                return
        raise KeyError(f"Panel '{panel_id}' not found.")

    def _find_seam(self, seam_id: str) -> dict[str, Any]:
        spec = self._require_spec()
        for s in spec.get("seams", []):
            if s["id"] == seam_id:
                return s
        raise KeyError(f"Seam '{seam_id}' not found. Available: {[s['id'] for s in spec.get('seams', [])]}")

    def _auto_remap_topology(self, remap_report: dict[str, Any] | None) -> dict[str, Any] | None:
        """Automatically remap seams, elastics, and trims via Rust `garment_seam_remap_after_edit`."""
        spec = self._require_spec()
        if not remap_report:
            return None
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

    def step(self, action_obj: dict[str, Any]) -> dict[str, Any]:
        """Execute one validated bounded action and return compact JSON observation + latency telemetry."""
        t0 = time.perf_counter()
        validate_action(action_obj)
        action = action_obj["action"]
        params = action_obj["params"]

        if action == "draft_garment":
            obs = self._op_draft_garment(params)
        elif action == "edit_panel":
            obs = self._op_edit_panel(params)
        elif action == "set_seam":
            obs = self._op_set_seam(params)
        elif action == "set_fabric":
            obs = self._op_set_fabric(params)
        elif action == "arrange":
            obs = self._op_arrange(params)
        elif action == "simulate_and_verify":
            obs = self._op_simulate_and_verify(params)
        elif action == "inspect_diagnostic":
            obs = self._op_inspect_diagnostic(params)
        elif action == "snapshot_or_rollback":
            obs = self._op_snapshot_or_rollback(params)
        else:  # pragma: no cover - blocked by JSON schema
            raise ValueError(f"Unknown action '{action}'")

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        result = {
            "ok": True,
            "action": action,
            "latency_ms": round(elapsed_ms, 2),
            "state_hash": self.state_hash()[:16],
            "observation": obs,
        }
        self.history.append({"action": action, "latency_ms": result["latency_ms"], "state_hash": result["state_hash"]})
        return result

    def _op_draft_garment(self, params: dict[str, Any]) -> dict[str, Any]:
        tmpl = params["template"]
        profile = params.get("profile", "womens_bunka")
        size = params.get("size", "M")
        pd_mm = float((params.get("overrides") or {}).get("particle_distance_mm", 35.0))

        if tmpl == "tailored_jacket_shirt":
            spec = build_tailored_jacket_shirt_benchmark(profile=profile, particle_distance_mm=pd_mm)
        elif tmpl == "trousers_shirred_blouse":
            spec = build_trousers_shirred_blouse_benchmark(profile=profile, particle_distance_mm=pd_mm)
        elif tmpl == "bodice_skirt":
            bf = draft_bodice_front("bodice_front", profile=profile, particle_distance_mm=pd_mm)
            bb = draft_bodice_back("bodice_back", profile=profile, particle_distance_mm=pd_mm)
            sf = draft_pleated_skirt_panel("skirt_front", pleat_type="box", pleat_count=4, particle_distance_mm=pd_mm)
            spec = {
                "schema_version": "2.0",
                "name": "bodice_skirt",
                "profile": profile,
                "fabrics": {},
                "panels": [bf, bb, sf],
                "seams": [
                    {
                        "id": "side_right",
                        "side_m": [{"panel": "bodice_front", "edge": "side_right"}],
                        "side_n": [{"panel": "bodice_back", "edge": "side_right"}],
                        "reverse": "reversed",
                        "seam_type": "flat",
                        "weld": True,
                        "add_bend_across_weld": True,
                    },
                    {
                        "id": "side_left",
                        "side_m": [{"panel": "bodice_front", "edge": "side_left"}],
                        "side_n": [{"panel": "bodice_back", "edge": "side_left"}],
                        "reverse": "reversed",
                        "seam_type": "flat",
                        "weld": True,
                        "add_bend_across_weld": True,
                    },
                ],
                "elastics": [],
                "solver": {"frames": 8, "two_stage_weld": True, "substeps": 4, "layer_shock": 4.0},
            }
        else:
            raise ValueError(f"Unsupported template '{tmpl}' for draft_garment")

        if size != "M":
            spec = grade_garment(spec, size)
        self.spec = spec
        self.avatar_verts, self.avatar_tris = build_procedural_avatar(profile=profile)
        self.last_pipeline_out = None
        self.last_verification = None
        wcheck = wearability_check(spec, profile=profile)
        return {
            "name": spec["name"],
            "profile": profile,
            "size": size,
            "panels": [p["id"] for p in spec["panels"]],
            "seam_count": len(spec.get("seams", [])),
            "wearability": wcheck,
        }

    def _op_edit_panel(self, params: dict[str, Any]) -> dict[str, Any]:
        spec = self._require_spec()
        panel_id = params["panel_id"]
        op = params["op"]
        args = params.get("args") or {}

        # --- Global / creation MD pattern ops that do not require an existing panel_id ---
        if op == "export_aama_dxf":
            target_panels = [self._find_panel(panel_id)] if panel_id != "*" else list(spec["panels"])
            res = pattern_op({"op": "export_aama_dxf", "panels": target_panels})
            dxf_text = res["dxf"]
            dxf_bytes = len(dxf_text.encode("utf-8"))
            out_path = args.get("output_path")
            if out_path:
                p = Path(out_path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(dxf_text, encoding="utf-8")
                return {
                    "op": op,
                    "path": str(p),
                    "bytes": dxf_bytes,
                    "panel_count": res["panel_count"],
                }
            return {"op": op, "panel_count": res["panel_count"], "dxf_bytes": dxf_bytes, "dxf": dxf_text}

        if op == "import_aama_dxf":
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
            return {"op": op, "imported_ids": [p["id"] for p in imported], "count": len(imported)}

        if op == "export_rul":
            table = args.get("table")
            if table is None:
                p_ref = self._find_panel(panel_id)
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
                return {
                    "op": op,
                    "path": str(p),
                    "bytes": rul_bytes,
                    "panel_count": 1,
                    "rule_count": res["rule_count"],
                }
            return {
                "op": op,
                "panel_id": panel_id,
                "rule_count": res["rule_count"],
                "bytes": rul_bytes,
                "rul": rul_text,
            }

        if op == "import_rul":
            rul_text = args.get("rul_text")
            if rul_text is None and args.get("input_path"):
                rul_text = Path(args["input_path"]).read_text(encoding="utf-8")
            if not rul_text:
                raise ValueError("import_rul requires args.rul_text or args.input_path")
            table = import_rul(rul_text)
            if panel_id != "*":
                p_ref = self._find_panel(panel_id)
                p_ref["grading_rules"] = list(table.get("rules", []))
            return {
                "op": op,
                "panel_id": panel_id,
                "base_size": table["base_size"],
                "sizes": table["sizes"],
                "rule_count": len(table.get("rules", [])),
                "table": table,
            }

        if op == "extract_obj_uv":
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
            return {
                "op": op,
                "extracted_ids": [p["id"] for p in extracted],
                "count": len(extracted),
            }

        if op == "draft_set_in_sleeve":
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
            existing_ids = {p["id"] for p in spec["panels"]}
            if panel_id in existing_ids:
                self._replace_panel(panel_id, res)
            else:
                spec["panels"].append(res)
            return {"op": op, "panel_id": res["id"], "vertex_count": len(res["outer_loop"])}

        if op == "draft_patch_pocket":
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
            existing_ids = {p["id"] for p in spec["panels"]}
            if panel_id in existing_ids:
                self._replace_panel(panel_id, res)
            else:
                spec["panels"].append(res)
            return {
                "op": op,
                "panel_id": res["id"],
                "layer": res["layer"],
                "named_edges": [e["name"] for e in res.get("named_edges", [])],
            }

        if op == "flatten_3d_patch":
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
            return {
                "op": op,
                "panel_id": res["panel"]["id"],
                "area_distortion_pct": res["area_distortion_pct"],
                "angle_distortion_deg": res["angle_distortion_deg"],
            }

        if op == "add_pleats":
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
            existing_ids = {p["id"] for p in spec["panels"]}
            if panel_id in existing_ids:
                self._replace_panel(panel_id, res)
            else:
                spec["panels"].append(res)
            return {"op": op, "panel_id": res["id"], "internal_lines": len(res.get("internal_lines", []))}

        if op == "add_symmetry_link":
            source_id = str(args.get("source_panel", panel_id))
            linked_id = str(args["linked_panel"])
            _ = self._find_panel(source_id)
            _ = self._find_panel(linked_id)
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
            self._find_panel(source_id)["symmetry_group"] = group_id
            self._find_panel(linked_id)["symmetry_group"] = group_id
            return {"op": op, "link": link, "total_links": len(spec["symmetry_links"])}

        if op == "propagate_symmetry":
            _ = self._find_panel(panel_id)
            links = args.get("links") if "links" in args else spec.get("symmetry_links", [])
            res = propagate_symmetry(spec["panels"], spec.get("seams", []), panel_id, list(links))
            spec["panels"] = res["panels"]
            spec["seams"] = res["seams"]
            return {
                "op": op,
                "edited_panel_id": panel_id,
                "panel_count": len(spec["panels"]),
                "seam_count": len(spec["seams"]),
                "remap_report": res["remap_report"],
            }

        # --- Per-panel ops requiring an existing panel_id ---
        panel = self._find_panel(panel_id)

        if op == "scale_ease":
            sx = float(args.get("sx", 1.05))
            sy = float(args.get("sy", 1.0))
            panel["outer_loop"] = [[round(x * sx, 5), round(y * sy, 5)] for x, y in panel["outer_loop"]]
        elif op == "set_particle_distance":
            panel["particle_distance_mm"] = float(args["particle_distance_mm"])
        elif op == "set_mesh_mode":
            panel["mesh_mode"] = str(args["mesh_mode"])
        elif op == "set_layer":
            panel["layer"] = int(args["layer"])
        elif op == "add_local_zone":
            panel.setdefault("zones", []).append(args["zone"])
        elif op == "add_internal_line":
            line = {
                "id": str(args["id"]),
                "points_2d": [[float(pt[0]), float(pt[1])] for pt in args["points_2d"]],
                "fold_angle_deg": args.get("fold_angle_deg"),
                "fold_strength": float(args.get("fold_strength", 0.0)),
            }
            panel.setdefault("internal_lines", []).append(line)
            return {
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
            self._replace_panel(panel_id, res["panel"])
            panel = res["panel"]
            spec.setdefault("seams", []).append(res["dart_seam"])
            return {
                "op": op,
                "panel_id": panel["id"],
                "dart_seam_id": res["dart_seam"]["id"],
                "internal_line_count": len(panel.get("internal_lines", [])),
            }
        elif op == "add_local_refinement":
            panel.setdefault("local_refinements", []).append(args["refinement"])
        elif op == "translate_loop":
            dx = float(args.get("dx", 0.0))
            dy = float(args.get("dy", 0.0))
            panel["outer_loop"] = [[round(x + dx, 5), round(y + dy, 5)] for x, y in panel["outer_loop"]]
        elif op == "walk_edge":
            panel_b = self._find_panel(str(args["panel_b_id"]))
            rep = pattern_op(
                {
                    "op": "walk_edge",
                    "panel_a": panel,
                    "edge_a": str(args["edge_a"]),
                    "panel_b": panel_b,
                    "edge_b": str(args["edge_b"]),
                }
            )
            return {"op": op, "panel_id": panel_id, "walk_report": rep}
        elif op == "walk_pattern":
            mobile = self._find_panel(str(args["mobile_panel_id"]))
            frame = walk_pattern(
                panel,
                str(args["stat_edge"]),
                mobile,
                str(args["mob_edge"]),
                u_walk=float(args.get("u_walk", 0.5)),
            )
            return {"op": op, "panel_id": panel_id, "walk_frame": frame}
        elif op == "true_edge":
            updated = pattern_op(
                {
                    "op": "true_edge",
                    "panel": panel,
                    "edge_name": str(args["edge_name"]),
                    "target_length_m": float(args["target_length_m"]),
                }
            )
            self._replace_panel(panel_id, updated)
            panel = updated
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
            self._replace_panel(panel_id, updated)
            panel = updated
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
            self._replace_panel(panel_id, updated)
            panel = updated
        elif op == "add_seam_allowance":
            updated = pattern_op(
                {
                    "op": "add_seam_allowance",
                    "panel": panel,
                    "allowance_m": float(args.get("allowance_m", 0.01)),
                }
            )
            self._replace_panel(panel_id, updated)
            panel = updated
        elif op == "set_edge_seam_allowance":
            updated = set_edge_seam_allowance(
                panel,
                str(args["edge_name"]),
                float(args["allowance_mm"]),
            )
            self._replace_panel(panel_id, updated)
            panel = updated
        elif op == "promote_to_brep":
            updated = promote_to_brep(panel)
            self._replace_panel(panel_id, updated)
            panel = updated
            return {
                "op": op,
                "panel_id": panel["id"],
                "anchor_count": len(panel.get("anchors", [])),
                "curve_edge_count": len(panel.get("curve_edges", [])),
            }
        elif op == "tessellate_brep":
            updated = tessellate_brep(panel, chord_tol_m=float(args.get("chord_tol_m", 0.001)))
            self._replace_panel(panel_id, updated)
            panel = updated
        elif op == "compute_cut_loop":
            res = compute_cut_loop(panel)
            panel["cut_loop"] = res["cut_loop"]
            return {
                "op": op,
                "panel_id": panel["id"],
                "cut_loop_vertex_count": len(res["cut_loop"]),
            }
        elif op == "trace_internal_shape":
            traced = trace_internal_shape(
                panel,
                [str(x) for x in args["line_ids"]],
                str(args.get("new_panel_id", f"{panel_id}_traced")),
            )
            spec["panels"].append(traced)
            return {
                "op": op,
                "source_panel_id": panel_id,
                "new_panel_id": traced["id"],
                "vertex_count": len(traced["outer_loop"]),
            }
        elif op == "convert_line_to_hole":
            updated = convert_line_to_hole(panel, str(args["line_id"]))
            self._replace_panel(panel_id, updated)
            panel = updated
            return {
                "op": op,
                "panel_id": panel["id"],
                "hole_count": len(panel.get("holes", [])),
            }
        elif op == "add_notch":
            notch = dict(args.get("notch") or args)
            updated = add_notch(panel, notch)
            self._replace_panel(panel_id, updated)
            panel = updated
            return {
                "op": op,
                "panel_id": panel["id"],
                "notch_count": len(panel.get("notches", [])),
            }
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
            remap_stats = self._auto_remap_topology(res.get("remap_report"))
            if res.get("seam"):
                spec.setdefault("seams", []).append(res["seam"])
            return {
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
            remap_stats = self._auto_remap_topology(res.get("remap_report"))
            if res.get("seam"):
                spec.setdefault("seams", []).append(res["seam"])
            return {
                "op": op,
                "replaced_panel_id": panel_id,
                "new_panels": [res["panel_a"]["id"], res["panel_b"]["id"]],
                "seam_added": res["seam"]["id"] if res.get("seam") else None,
                "remap_stats": remap_stats,
            }
        elif op == "merge_panels":
            panel_b_id = str(args["panel_b_id"])
            panel_b = self._find_panel(panel_b_id)
            merged = merge_panels(
                panel,
                str(args["edge_a"]),
                panel_b,
                str(args["edge_b"]),
                str(args.get("merged_id", f"{panel_id}_merged")),
            )
            remap_report = merged.pop("remap_report", None)
            spec["panels"] = [p for p in spec["panels"] if p["id"] not in (panel_id, panel_b_id)]
            spec["panels"].append(merged)
            remap_stats = self._auto_remap_topology(remap_report)
            return {
                "op": op,
                "merged_id": merged["id"],
                "vertex_count": len(merged["outer_loop"]),
                "remap_stats": remap_stats,
            }
        elif op == "unfold":
            unfolded = unfold_panel(
                panel,
                str(args["fold_edge_name"]),
                str(args.get("new_id", panel_id)),
            )
            remap_report = unfolded.pop("remap_report", None)
            self._replace_panel(panel_id, unfolded)
            remap_stats = self._auto_remap_topology(remap_report)
            panel = unfolded
            return {
                "panel_id": panel["id"],
                "op": op,
                "layer": panel["layer"],
                "pd_mm": panel["particle_distance_mm"],
                "vertex_count": len(panel["outer_loop"]),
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
            return {"op": op, "source_panel_id": panel_id, "cloned_id": cloned["id"]}
        elif op == "add_edge_dart":
            res = add_edge_dart(
                panel,
                str(args["edge_name"]),
                float(args.get("center_u", 0.5)),
                float(args.get("dart_width_m", 0.025)),
                float(args.get("dart_depth_m", 0.08)),
                str(args.get("dart_name", "dart")),
            )
            self._replace_panel(panel_id, res["panel"])
            remap_stats = self._auto_remap_topology(res.get("remap_report"))
            spec.setdefault("seams", []).append(res["dart_seam"])
            return {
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
            self._replace_panel(panel_id, res["panel"])
            remap_stats = self._auto_remap_topology(res.get("remap_report"))
            return {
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
            remap_report = updated.pop("remap_report", None)
            self._replace_panel(panel_id, updated)
            remap_stats = self._auto_remap_topology(remap_report)
            panel = updated
            return {
                "panel_id": panel["id"],
                "op": op,
                "layer": panel["layer"],
                "pd_mm": panel["particle_distance_mm"],
                "vertex_count": len(panel["outer_loop"]),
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
            self._replace_panel(panel_id, updated)
            panel = updated
        elif op == "grade_pointwise":
            rules = list(args.get("rules") or panel.get("grading_rules") or [])
            updated = grade_pointwise(panel, rules, size_steps=float(args.get("size_steps", 1.0)))
            self._replace_panel(panel_id, updated)
            panel = updated
        else:
            raise ValueError(f"Unsupported edit_panel op '{op}'")

        return {
            "panel_id": panel["id"],
            "op": op,
            "layer": panel["layer"],
            "pd_mm": panel["particle_distance_mm"],
            "vertex_count": len(panel["outer_loop"]),
        }

    def _op_set_seam(self, params: dict[str, Any]) -> dict[str, Any]:
        spec = self._require_spec()
        op = params.get("op", "upsert")

        if op == "sync_seam_anchors_from_notches":
            seam_id = params.get("seam_id")
            if seam_id and seam_id != "*":
                seam = self._find_seam(seam_id)
                res = sync_seam_anchors_from_notches(spec["panels"], seam=seam)
                for idx, s in enumerate(spec.get("seams", [])):
                    if s["id"] == seam_id:
                        spec["seams"][idx] = res["seam"]
                        break
                return {
                    "op": op,
                    "seam_id": seam_id,
                    "anchors_synced": res["anchors_synced"],
                    "anchors": res["seam"].get("anchors", []),
                }
            res = sync_seam_anchors_from_notches(spec["panels"], seams=spec.get("seams", []))
            spec["seams"] = res["seams"]
            return {"op": op, "seam_id": "*", "anchors_synced": res["anchors_synced"]}

        if op == "remap_after_edit":
            remap_report = params.get("remap_report")
            if not remap_report:
                raise ValueError("set_seam(op='remap_after_edit') requires params.remap_report")
            stats = self._auto_remap_topology(remap_report)
            return {"op": op, "stats": stats, "seam_count": len(spec.get("seams", []))}

        # Default "upsert": update an existing seam or create a new one (supporting target="internal_line")
        seam_id = params.get("seam_id")
        if not seam_id:
            raise ValueError("set_seam requires params.seam_id")

        seams = spec.setdefault("seams", [])
        existing = next((s for s in seams if s["id"] == seam_id), None)
        if existing is None:
            if "side_m" not in params or "side_n" not in params:
                raise KeyError(
                    f"Seam '{seam_id}' not found and side_m/side_n not supplied to create it. "
                    f"Available: {[s['id'] for s in seams]}"
                )
            existing = {
                "id": seam_id,
                "side_m": copy.deepcopy(params["side_m"]),
                "side_n": copy.deepcopy(params["side_n"]),
                "reverse": params.get("reverse", "auto"),
                "seam_type": params.get("seam_type", "flat"),
                "weld": bool(params.get("weld", True)),
                "add_bend_across_weld": bool(params.get("add_bend_across_weld", True)),
            }
            seams.append(existing)
            created = True
        else:
            created = False
            for k in ("side_m", "side_n"):
                if k in params:
                    existing[k] = copy.deepcopy(params[k])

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
        ):
            if k in params:
                existing[k] = params[k]
        if "tape_stiffness" in params:
            existing["tape"] = {"stiffness": float(params["tape_stiffness"]), "width_mm": 8.0}
        return {
            "seam_id": existing["id"],
            "created": created,
            "seam_type": existing.get("seam_type"),
            "reverse": existing.get("reverse"),
        }

    def _op_set_fabric(self, params: dict[str, Any]) -> dict[str, Any]:
        spec = self._require_spec()
        panel = self._find_panel(params["panel_id"])
        val = params["preset_or_params"]
        if isinstance(val, str):
            _ = self.fabrics.get(val)  # verify preset exists
            panel["fabric"] = val
        elif isinstance(val, dict):
            fname = str(val.get("name", f"custom_{panel['id']}"))
            spec.setdefault("fabrics", {})[fname] = val
            panel["fabric"] = fname
        return {"panel_id": panel["id"], "fabric": panel["fabric"]}

    def _op_arrange(self, params: dict[str, Any]) -> dict[str, Any]:
        panel = self._find_panel(params["panel_id"])
        panel["arrange"] = copy.deepcopy(params["arrange_spec"])
        return {"panel_id": panel["id"], "arrange_kind": panel["arrange"].get("kind")}

    def _op_simulate_and_verify(self, params: dict[str, Any]) -> dict[str, Any]:
        spec = self._require_spec()
        op = params.get("op", "simulate")

        if op == "set_solver_v3":
            cfg = dict(params.get("solver_v3") or {})
            if not cfg:
                cfg = {"paradigm": "avbd_schur_paa"}
            spec["solver_v3"] = cfg
            validate_garment_spec_v2(spec)
            return {"op": op, "solver_v3": spec["solver_v3"]}

        if op == "compute_adjoint_sensitivity":
            v3_cfg = dict(spec.get("solver_v3") or {"paradigm": "avbd_schur_paa"})
            if params.get("solver_v3"):
                v3_cfg.update(params["solver_v3"])
            v3_cfg["enable_adjoint"] = True
            spec["solver_v3"] = v3_cfg

            solver_cfg = spec.setdefault("solver", {})
            for k in ("substeps", "layer_shock"):
                if k in params:
                    solver_cfg[k] = params[k]

            pinned = params.get("pinned_vertices")
            req = build_pipeline_request(
                spec,
                avatar_verts=self.avatar_verts,
                avatar_tris=self.avatar_tris,
                pinned_vertices=pinned,
            )
            req["frames"] = 0
            frames = int(params.get("frames", 4))
            with create_solver_session(req) as sess:
                sess.set_config_v3(v3_cfg)
                diag = sess.drape_v3(frames=frames)
                cur_pos = sess.positions_view().copy()
                if params.get("target_positions") is not None:
                    targets = np.asarray(params["target_positions"], dtype=np.float32)
                else:
                    targets = cur_pos.copy()
                    cx = float(cur_pos[:, 0].mean())
                    y_min = float(cur_pos[:, 1].min())
                    y_span = max(float(cur_pos[:, 1].max()) - y_min, 1e-3)
                    # Non-rigid drape target (slight ease expansion + gravity sag toward hem)
                    targets[:, 0] = cx + (cur_pos[:, 0] - cx) * 1.03
                    targets[:, 1] -= 0.025 * ((cur_pos[:, 1].max() - cur_pos[:, 1]) / y_span)
                weights = params.get("vertex_weights")
                adj = sess.compute_adjoint_sensitivity(targets, vertex_weights=weights)
            return {
                "op": op,
                "num_verts": int(cur_pos.shape[0]),
                "diagnostics": diag,
                "adjoint": adj,
            }

        # Standard simulate or run_drape_v3
        if op == "run_drape_v3":
            v3_cfg = dict(spec.get("solver_v3") or {"paradigm": "avbd_schur_paa"})
            if params.get("solver_v3"):
                v3_cfg.update(params["solver_v3"])
            spec["solver_v3"] = v3_cfg
        elif params.get("solver_v3"):
            spec["solver_v3"] = dict(params["solver_v3"])

        solver_cfg = spec.setdefault("solver", {})
        for k in ("frames", "two_stage_weld", "substeps", "layer_shock"):
            if k in params:
                solver_cfg[k] = params[k]
        out = execute_garment_pipeline(
            spec,
            avatar_verts=self.avatar_verts,
            avatar_tris=self.avatar_tris,
            run_wearability_gate=True,
            export_newton=False,
            pinned_vertices=params.get("pinned_vertices"),
        )
        self.last_pipeline_out = out
        self.last_verification = verify_garment_state(out["wearability"], out["result"])
        return self.last_verification

    def _op_inspect_diagnostic(self, params: dict[str, Any]) -> dict[str, Any]:
        spec = self._require_spec()
        mode = params.get("mode", "fit")
        if mode == "inspect_mesh_quality":
            panel_id = params.get("panel_id", "*")
            if panel_id and panel_id != "*":
                panel = self._find_panel(panel_id)
                rep = inspect_mesh_quality(panel)
                return {"mode": mode, "panel_id": panel_id, **rep}
            reports = {p["id"]: inspect_mesh_quality(p) for p in spec["panels"]}
            min_angle = min((r["min_angle_deg"] for r in reports.values()), default=0.0)
            total_slivers = sum(int(r["sliver_count_lt_10deg"]) for r in reports.values())
            return {
                "mode": mode,
                "panel_count": len(reports),
                "min_angle_deg": min_angle,
                "total_sliver_count_lt_10deg": total_slivers,
                "panels": reports,
            }

        if self.last_pipeline_out is None:
            raise RuntimeError("No simulation result available. Run `simulate_and_verify` first.")
        out_png = params.get("output_png") or str(self.work_dir / f"som_{spec.get('name', 'garment')}_{mode}.png")
        return render_som_diagnostic_sheet(spec, self.last_pipeline_out["result"], out_png, mode=mode)

    def _op_snapshot_or_rollback(self, params: dict[str, Any]) -> dict[str, Any]:
        op = params["op"]
        if op == "list":
            return {"snapshots": sorted(self.snapshots.keys())}
        label = params.get("label") or f"snap_{len(self.snapshots)}"
        if op == "snapshot":
            self.snapshots[label] = {
                "spec": copy.deepcopy(self.spec),
                "last_verification": copy.deepcopy(self.last_verification),
                "hash": self.state_hash(),
            }
            return {"op": "snapshot", "label": label, "hash": self.snapshots[label]["hash"][:16]}
        if op == "rollback":
            if label not in self.snapshots:
                raise KeyError(f"Snapshot '{label}' not found. Available: {sorted(self.snapshots)}")
            snap = self.snapshots[label]
            self.spec = copy.deepcopy(snap["spec"])
            self.last_verification = copy.deepcopy(snap["last_verification"])
            self.last_pipeline_out = None
            return {"op": "rollback", "label": label, "restored_hash": self.state_hash()[:16]}
        raise ValueError(f"Unknown snapshot_or_rollback op '{op}'")

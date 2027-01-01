"""TailorCraft-Harness v1 stateful agent environment with 8 bounded tools, MD CAD ops & bit-exact rollback."""

from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from ..blocks import (
    add_internal_dart,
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
from ..native import pattern_op
from ..pipeline import execute_garment_pipeline
from .schema import validate_action
from .som_renderer import render_som_diagnostic_sheet
from .verifier import verify_garment_state


class TailorCraftEnv:
    """Bounded 8-tool agent harness over Rust 2024 garment engine (aligned with HairCraft-Harness v3)."""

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

        # Global / creation MD pattern ops that do not require an existing panel_id
        if op == "export_aama_dxf":
            target_panels = (
                [self._find_panel(panel_id)]
                if panel_id != "*"
                else list(spec["panels"])
            )
            res = pattern_op({"op": "export_aama_dxf", "panels": target_panels})
            out_path = args.get("output_path")
            if out_path:
                Path(out_path).write_text(res["dxf"], encoding="utf-8")
            return {"op": op, "panel_count": res["panel_count"], "dxf_bytes": len(res["dxf"]), "dxf": res["dxf"]}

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
        elif op == "add_internal_dart":
            cx, cy = args.get("center_xy", [0.0, 0.15])
            add_internal_dart(panel, (float(cx), float(cy)), float(args.get("length_m", 0.12)), float(args.get("width_m", 0.02)))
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
        elif op == "cut_and_sew":
            res = pattern_op(
                {
                    "op": "cut_and_sew",
                    "panel": panel,
                    "cut_p0": [float(args["cut_p0"][0]), float(args["cut_p0"][1])],
                    "cut_p1": [float(args["cut_p1"][0]), float(args["cut_p1"][1])],
                    "new_id_a": str(args.get("new_id_a", f"{panel_id}_a")),
                    "new_id_b": str(args.get("new_id_b", f"{panel_id}_b")),
                    "seam_id": str(args.get("seam_id", f"cut_seam_{panel_id}")),
                    "sew": bool(args.get("sew", True)),
                }
            )
            spec["panels"] = [p for p in spec["panels"] if p["id"] != panel_id]
            spec["panels"].extend([res["panel_a"], res["panel_b"]])
            if res.get("seam"):
                spec.setdefault("seams", []).append(res["seam"])
            return {
                "op": op,
                "replaced_panel_id": panel_id,
                "new_panels": [res["panel_a"]["id"], res["panel_b"]["id"]],
                "seam_added": res["seam"]["id"] if res.get("seam") else None,
            }
        elif op == "merge_panels":
            panel_b_id = str(args["panel_b_id"])
            panel_b = self._find_panel(panel_b_id)
            merged = pattern_op(
                {
                    "op": "merge_panels",
                    "panel_a": panel,
                    "edge_a": str(args["edge_a"]),
                    "panel_b": panel_b,
                    "edge_b": str(args["edge_b"]),
                    "merged_id": str(args.get("merged_id", f"{panel_id}_merged")),
                }
            )
            spec["panels"] = [p for p in spec["panels"] if p["id"] not in (panel_id, panel_b_id)]
            spec["panels"].append(merged)
            return {"op": op, "merged_id": merged["id"], "vertex_count": len(merged["outer_loop"])}
        elif op == "unfold":
            unfolded = pattern_op(
                {
                    "op": "unfold",
                    "panel": panel,
                    "fold_edge_name": str(args["fold_edge_name"]),
                    "new_id": str(args.get("new_id", panel_id)),
                }
            )
            self._replace_panel(panel_id, unfolded)
            panel = unfolded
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
            res = pattern_op(
                {
                    "op": "add_edge_dart",
                    "panel": panel,
                    "edge_name": str(args["edge_name"]),
                    "center_u": float(args.get("center_u", 0.5)),
                    "dart_width_m": float(args.get("dart_width_m", 0.025)),
                    "dart_depth_m": float(args.get("dart_depth_m", 0.08)),
                    "dart_name": str(args.get("dart_name", "dart")),
                }
            )
            self._replace_panel(panel_id, res["panel"])
            spec.setdefault("seams", []).append(res["dart_seam"])
            return {"op": op, "panel_id": panel_id, "dart_seam_id": res["dart_seam"]["id"]}
        elif op == "rotate_dart":
            res = pattern_op(
                {
                    "op": "rotate_dart",
                    "panel": panel,
                    "dart_leg_a": str(args["dart_leg_a"]),
                    "dart_leg_b": str(args["dart_leg_b"]),
                    "pivot_xy": [float(args["pivot_xy"][0]), float(args["pivot_xy"][1])],
                    "target_edge_name": str(args["target_edge_name"]),
                    "target_u": float(args.get("target_u", 0.5)),
                }
            )
            self._replace_panel(panel_id, res["panel"])
            return {"op": op, "panel_id": panel_id, "rotated_angle_deg": res["rotated_angle_deg"]}
        elif op == "slash_and_spread":
            updated = pattern_op(
                {
                    "op": "slash_and_spread",
                    "panel": panel,
                    "slash_edge_name": str(args["slash_edge_name"]),
                    "slash_u": float(args.get("slash_u", 0.5)),
                    "hinge_xy": [float(args["hinge_xy"][0]), float(args["hinge_xy"][1])],
                    "amount": float(args.get("amount", 15.0)),
                    "mode": str(args.get("mode", "pivot_angle_deg")),
                }
            )
            self._replace_panel(panel_id, updated)
            panel = updated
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
        seam = self._find_seam(params["seam_id"])
        for k in ("seam_type", "reverse", "fold_angle_deg", "fold_strength", "anchors", "weld", "compliance"):
            if k in params:
                seam[k] = params[k]
        if "tape_stiffness" in params:
            seam["tape"] = {"stiffness": float(params["tape_stiffness"]), "width_mm": 8.0}
        return {"seam_id": seam["id"], "seam_type": seam.get("seam_type"), "reverse": seam.get("reverse")}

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
        )
        self.last_pipeline_out = out
        self.last_verification = verify_garment_state(out["wearability"], out["result"])
        return self.last_verification

    def _op_inspect_diagnostic(self, params: dict[str, Any]) -> dict[str, Any]:
        spec = self._require_spec()
        if self.last_pipeline_out is None:
            raise RuntimeError("No simulation result available. Run `simulate_and_verify` first.")
        mode = params.get("mode", "fit")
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

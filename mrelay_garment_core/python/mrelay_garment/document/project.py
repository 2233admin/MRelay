"""GarmentProject document model, `.mrproj` v1.1 persistence, and 2D/3D scene builders.

Strict DAG Layer L2 (`document`): imports only from `native`, `catalog/`, and `.history`.
"""

from __future__ import annotations

import copy
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..catalog.garments import build_template_garment
from ..catalog.measurements import (
    BodyMeasurements,
    build_procedural_avatar,
    get_profile,
    resolve_measurements,
)
from ..native import check_sewing_lengths, compute_cut_loop, topstitch_polylines
from .history import HistoryStack, canonical_state_hash

MRPROJ_FORMAT = "mrelay_garment_project"
MRPROJ_VERSION = "1.1"

_SEAM_PALETTE: tuple[str, ...] = (
    "#2563EB",
    "#DC2626",
    "#059669",
    "#D97706",
    "#7C3AED",
    "#DB2777",
    "#0891B2",
    "#65A30D",
    "#EA580C",
    "#4F46E5",
    "#0D9488",
    "#B91C1C",
)


def parse_obj_mesh(obj_text: str) -> tuple[list[list[float]], list[list[int]]]:
    """Parse Wavefront OBJ vertices and triangulated faces (supports quads/ngons and negative indices)."""
    verts: list[list[float]] = []
    tris: list[list[int]] = []
    for raw_line in str(obj_text or "").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("v "):
            parts = line.split()
            if len(parts) >= 4:
                try:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
                except ValueError:
                    continue
        elif line.startswith("f "):
            toks = line.split()[1:]
            face_idx: list[int] = []
            n_v = len(verts)
            for tok in toks:
                raw_vi = tok.split("/")[0]
                if not raw_vi:
                    continue
                try:
                    vi = int(raw_vi)
                except ValueError:
                    continue
                idx = vi - 1 if vi > 0 else n_v + vi
                if 0 <= idx < n_v:
                    face_idx.append(idx)
            if len(face_idx) >= 3:
                v0 = face_idx[0]
                for k in range(1, len(face_idx) - 1):
                    tris.append([v0, face_idx[k], face_idx[k + 1]])
    return verts, tris


def _loop_bbox(points: list[list[float]]) -> dict[str, float]:
    if not points:
        return {"min_x": 0.0, "min_y": 0.0, "max_x": 0.0, "max_y": 0.0, "width": 0.0, "height": 0.0}
    xs = [float(p[0]) for p in points]
    ys = [float(p[1]) for p in points]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    return {
        "min_x": round(min_x, 5),
        "min_y": round(min_y, 5),
        "max_x": round(max_x, 5),
        "max_y": round(max_y, 5),
        "width": round(max_x - min_x, 5),
        "height": round(max_y - min_y, 5),
    }


def _has_seam_allowance(panel: dict[str, Any]) -> bool:
    if float(panel.get("seam_allowance_default_mm", 0.0) or 0.0) > 0.0:
        return True
    for ce in panel.get("curve_edges") or []:
        if float(ce.get("seam_allowance_mm", 0.0) or 0.0) > 0.0:
            return True
    return False


class GarmentProject:
    """Stateful garment CAD + simulation document tracking stages 1–7, history, MD Core state, and 2D/3D scenes."""

    def __init__(
        self,
        spec: dict[str, Any],
        body: BodyMeasurements | None = None,
        profile: str | None = None,
        history: HistoryStack | None = None,
        last_drape: dict[str, Any] | None = None,
        active_stage: int = 2,
        metadata: dict[str, Any] | None = None,
        initial_label: str = "Initial garment state",
        avatar_obj_text: str | None = None,
    ) -> None:
        self.spec: dict[str, Any] = copy.deepcopy(spec)
        self.profile: str = str(profile or self.spec.get("profile") or "womens_bunka")
        prof = get_profile(self.profile)

        if body is not None:
            self.body: BodyMeasurements = body
        elif isinstance(self.spec.get("avatar"), dict) and isinstance(
            self.spec["avatar"].get("measurements"), dict
        ):
            self.body = BodyMeasurements.from_dict(self.spec["avatar"]["measurements"])
        else:
            self.body = prof["default_body"]

        self.spec.setdefault("schema_version", "2.0")
        self.spec["profile"] = self.profile
        self.spec.setdefault("fabrics", {})
        self.spec.setdefault("seams", [])
        self.spec.setdefault("elastics", [])
        self.spec.setdefault("trims", [])
        existing_av = self.spec.get("avatar") if isinstance(self.spec.get("avatar"), dict) else {}
        av_payload: dict[str, Any] = copy.deepcopy(existing_av)
        av_payload["profile"] = self.profile
        av_payload["size"] = str(self.spec.get("size") or existing_av.get("size") or "M")
        av_payload["measurements"] = self.body.to_dict()
        if "auto_fit_bv_from_mesh" in existing_av:
            av_payload["auto_fit_bv_from_mesh"] = bool(existing_av["auto_fit_bv_from_mesh"])
        self.spec["avatar"] = av_payload

        self.avatar_obj_text: str | None = (
            str(avatar_obj_text) if avatar_obj_text is not None and str(avatar_obj_text).strip() else None
        )
        self.active_stage: int = max(1, min(7, int(active_stage)))
        self.last_drape: dict[str, Any] | None = copy.deepcopy(last_drape) if last_drape else None
        now = datetime.now(timezone.utc).isoformat()
        self.metadata: dict[str, Any] = {
            "format": MRPROJ_FORMAT,
            "format_version": MRPROJ_VERSION,
            "created_at": now,
            "updated_at": now,
            **(copy.deepcopy(metadata) if metadata else {}),
        }

        if history is not None:
            self.history: HistoryStack = history
        else:
            self.history = HistoryStack()
            self.history.push(
                self.spec,
                label=initial_label,
                command_kind="init",
                summary={
                    "panel_count": len(self.spec.get("panels", [])),
                    "seam_count": len(self.spec.get("seams", [])),
                },
            )

    @classmethod
    def from_template(
        cls,
        template: str = "bodice_shirt",
        profile: str = "womens_bunka",
        size: str = "M",
        body: BodyMeasurements | None = None,
        fabric: str | None = None,
        particle_distance_mm: float = 35.0,
    ) -> GarmentProject:
        """Create a new GarmentProject from one of the canonical outfit templates."""
        resolved_body = body if body is not None else resolve_measurements(size_code=size, profile=profile)
        spec = build_template_garment(
            template=template,
            body=resolved_body,
            profile=profile,
            fabric=fabric,
            size=size,
            particle_distance_mm=particle_distance_mm,
        )
        return cls(
            spec=spec,
            body=resolved_body,
            profile=profile,
            active_stage=2,
            metadata={"template": template, "size": size},
            initial_label=f"Create garment from template '{template}' ({size})",
        )

    @classmethod
    def from_spec(
        cls,
        spec: dict[str, Any],
        body: BodyMeasurements | None = None,
        profile: str | None = None,
        avatar_obj_text: str | None = None,
    ) -> GarmentProject:
        """Wrap an existing GarmentSpecV2 dict inside a GarmentProject."""
        return cls(
            spec=spec,
            body=body,
            profile=profile,
            active_stage=2,
            initial_label=f"Load spec '{spec.get('name', 'unnamed')}'",
            avatar_obj_text=avatar_obj_text,
        )

    def state_hash(self) -> str:
        """Deterministic SHA-256 hash of the current `spec`."""
        return canonical_state_hash(self.spec)

    def panel_ids(self) -> list[str]:
        return [str(p["id"]) for p in self.spec.get("panels", [])]

    def get_panel(self, panel_id: str) -> dict[str, Any]:
        for p in self.spec.get("panels", []):
            if p["id"] == panel_id:
                return p
        raise KeyError(f"Panel '{panel_id}' not found. Available: {self.panel_ids()}")

    def replace_panel(self, panel_id: str, new_panel: dict[str, Any]) -> None:
        for idx, p in enumerate(self.spec.get("panels", [])):
            if p["id"] == panel_id:
                self.spec["panels"][idx] = new_panel
                return
        raise KeyError(f"Panel '{panel_id}' not found. Available: {self.panel_ids()}")

    def named_edges(self, panel_id: str) -> list[str]:
        panel = self.get_panel(panel_id)
        return [str(e["name"]) for e in panel.get("named_edges", [])]

    def avatar_mesh(self) -> tuple[list[list[float]], list[list[int]]]:
        """Return custom imported OBJ avatar mesh when loaded, otherwise build procedural humanoid collider."""
        if self.avatar_obj_text:
            verts, tris = parse_obj_mesh(self.avatar_obj_text)
            if len(verts) >= 3 and len(tris) >= 1:
                return verts, tris
        return build_procedural_avatar(profile=self.profile, body=self.body)

    def to_mrproj_dict(self) -> dict[str, Any]:
        """Serialize the complete GarmentProject to a self-contained `.mrproj` v1.1 JSON dict."""
        self.metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        self.metadata["format_version"] = MRPROJ_VERSION
        payload: dict[str, Any] = {
            "format": MRPROJ_FORMAT,
            "format_version": MRPROJ_VERSION,
            "active_stage": self.active_stage,
            "profile": self.profile,
            "body": self.body.to_dict(),
            "spec": copy.deepcopy(self.spec),
            "avatar_obj_text": self.avatar_obj_text,
            "state_hash": self.state_hash(),
            "metadata": copy.deepcopy(self.metadata),
            "history": self.history.to_dict(),
            "last_drape": copy.deepcopy(self.last_drape) if self.last_drape is not None else None,
        }
        return payload

    def save_mrproj(self, path: str | Path) -> dict[str, Any]:
        """Write the project to a `.mrproj` JSON file on disk."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_mrproj_dict()
        raw = json.dumps(payload, indent=2, ensure_ascii=False)
        out_path.write_text(raw, encoding="utf-8")
        return {
            "path": str(out_path),
            "bytes": len(raw.encode("utf-8")),
            "state_hash": payload["state_hash"],
        }

    @classmethod
    def from_mrproj_dict(cls, data: dict[str, Any]) -> GarmentProject:
        """Deserialize a GarmentProject from a `.mrproj` v1.0 or v1.1 dict."""
        if not isinstance(data, dict) or "spec" not in data:
            raise ValueError("Invalid .mrproj payload: missing 'spec' field.")
        profile = str(data.get("profile") or data["spec"].get("profile") or "womens_bunka")
        body = (
            BodyMeasurements.from_dict(data["body"])
            if isinstance(data.get("body"), dict)
            else None
        )
        hist = HistoryStack.from_dict(data["history"]) if isinstance(data.get("history"), dict) else None
        avatar_obj_text = data.get("avatar_obj_text")
        return cls(
            spec=data["spec"],
            body=body,
            profile=profile,
            history=hist,
            last_drape=data.get("last_drape"),
            active_stage=int(data.get("active_stage", 2)),
            metadata=data.get("metadata"),
            avatar_obj_text=str(avatar_obj_text) if isinstance(avatar_obj_text, str) else None,
        )

    @classmethod
    def load_mrproj(cls, path: str | Path) -> GarmentProject:
        """Load a GarmentProject from a `.mrproj` v1.0 or v1.1 JSON file on disk."""
        in_path = Path(path)
        data = json.loads(in_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "spec" not in data:
            raise ValueError(f"Invalid .mrproj file at {in_path}: missing 'spec' field.")
        return cls.from_mrproj_dict(data)

    def summary(self) -> dict[str, Any]:
        """Compact JSON overview for Studio UI headers and AI agent context."""
        panels = self.spec.get("panels", [])
        seams = self.spec.get("seams", [])
        fabrics = sorted({str(p.get("fabric", "")) for p in panels if p.get("fabric")})
        drape_diag = None
        if isinstance(self.last_drape, dict):
            drape_diag = copy.deepcopy(self.last_drape.get("diagnostics"))
        return {
            "name": str(self.spec.get("name", "untitled_garment")),
            "profile": self.profile,
            "size": str(self.spec.get("size") or (self.spec.get("avatar") or {}).get("size") or "M"),
            "active_stage": self.active_stage,
            "panel_count": len(panels),
            "panel_ids": [str(p["id"]) for p in panels],
            "seam_count": len(seams),
            "elastic_count": len(self.spec.get("elastics", [])),
            "trim_count": len(self.spec.get("trims", [])),
            "pin_count": len(self.spec.get("pins", [])),
            "tack_count": len(self.spec.get("tacks", [])),
            "zipper_count": len(self.spec.get("zippers", [])),
            "topstitch_count": len(self.spec.get("topstitches", [])),
            "puckering_count": len(self.spec.get("puckerings", [])),
            "seam_tape_count": len(self.spec.get("seam_tapes", [])),
            "steam_zone_count": len(self.spec.get("steam_zones", [])),
            "avatar_obj_loaded": bool(self.avatar_obj_text),
            "fabrics": fabrics,
            "body": self.body.to_dict(),
            "history_cursor": self.history.cursor,
            "history_length": len(self.history),
            "can_undo": self.history.can_undo,
            "can_redo": self.history.can_redo,
            "state_hash": self.state_hash(),
            "has_drape": self.last_drape is not None,
            "last_drape_diagnostics": drape_diag,
        }

    def get_2d_scene(self) -> dict[str, Any]:
        """Return normalized 2D B-Rep geometry, MD panel states, live seam-length alerts, and topstitch polylines."""
        panels = list(self.spec.get("panels", []))
        seams = list(self.spec.get("seams", []))
        scene_panels: list[dict[str, Any]] = []
        panel_by_id: dict[str, dict[str, Any]] = {}
        all_pts: list[list[float]] = []

        for idx, p in enumerate(panels):
            pid = str(p["id"])
            panel_by_id[pid] = p
            outer_loop = [[float(pt[0]), float(pt[1])] for pt in p.get("outer_loop", [])]
            cut_loop: list[list[float]] | None = None
            if p.get("cut_loop"):
                cut_loop = [[float(pt[0]), float(pt[1])] for pt in p["cut_loop"]]
            elif _has_seam_allowance(p):
                computed = compute_cut_loop(p)
                raw_cl = computed.get("cut_loop") or []
                if raw_cl:
                    cut_loop = [[float(pt[0]), float(pt[1])] for pt in raw_cl]

            pts_for_bbox = list(outer_loop)
            if cut_loop:
                pts_for_bbox.extend(cut_loop)
            bbox = _loop_bbox(pts_for_bbox)
            all_pts.extend(pts_for_bbox)

            scene_panels.append(
                {
                    "id": pid,
                    "index": idx,
                    "fabric": str(p.get("fabric", "")),
                    "layer": int(p.get("layer", 0)),
                    "grain_deg": float(p.get("grain_deg", 0.0)),
                    "particle_distance_mm": float(p.get("particle_distance_mm", 20.0)),
                    "mesh_mode": str(p.get("mesh_mode", "tri")),
                    "seam_allowance_default_mm": float(p.get("seam_allowance_default_mm", 0.0) or 0.0),
                    "frozen": bool(p.get("frozen", False)),
                    "strengthened": bool(p.get("strengthened", False)),
                    "strengthen_scale": float(p.get("strengthen_scale", 4.0) or 4.0),
                    "deactivated": bool(p.get("deactivated", False)),
                    "deactivate_sewing": bool(p.get("deactivate_sewing", True)),
                    "solidify_strength": float(p.get("solidify_strength", 0.0) or 0.0),
                    "shrinkage_warp": float(p.get("shrinkage_warp", 1.0) or 1.0),
                    "shrinkage_weft": float(p.get("shrinkage_weft", 1.0) or 1.0),
                    "thickness_mm": float(p.get("thickness_mm", 1.0) or 1.0),
                    "outer_loop": outer_loop,
                    "cut_loop": cut_loop,
                    "anchors": copy.deepcopy(p.get("anchors") or []),
                    "curve_edges": copy.deepcopy(p.get("curve_edges") or []),
                    "named_edges": copy.deepcopy(p.get("named_edges") or []),
                    "internal_lines": copy.deepcopy(p.get("internal_lines") or []),
                    "holes": copy.deepcopy(p.get("holes") or []),
                    "notches": copy.deepcopy(p.get("notches") or []),
                    "zones": copy.deepcopy(p.get("zones") or []),
                    "bbox": bbox,
                }
            )

        scene_seams: list[dict[str, Any]] = []
        for s_idx, s in enumerate(seams):
            scene_seams.append(
                {
                    "id": str(s["id"]),
                    "color_index": s_idx % len(_SEAM_PALETTE),
                    "color_hex": _SEAM_PALETTE[s_idx % len(_SEAM_PALETTE)],
                    "side_m": copy.deepcopy(s.get("side_m") or []),
                    "side_n": copy.deepcopy(s.get("side_n") or []),
                    "seam_type": str(s.get("seam_type", "flat")),
                    "seam_line_type": str(s.get("seam_line_type", "custom")),
                    "fold_angle_deg": float(s.get("fold_angle_deg", 180.0)),
                    "fold_strength": float(s.get("fold_strength", 50.0)),
                    "reverse": str(s.get("reverse", "auto")),
                    "anchors": copy.deepcopy(s.get("anchors") or []),
                    "weld": bool(s.get("weld", True)),
                }
            )

        # Live MD sewing-length alerts (threshold = 25.4 mm / 1 inch)
        seam_length_alerts: list[dict[str, Any]] = []
        if panels and seams:
            try:
                norm_seams = [
                    {**s, "seam_line_type": str(s["seam_line_type"]).lower()}
                    if isinstance(s.get("seam_line_type"), str) and s["seam_line_type"] != s["seam_line_type"].lower()
                    else s
                    for s in seams
                ]
                chk = check_sewing_lengths(panels, norm_seams, threshold_mm=25.4)
                seam_length_alerts = list(chk.get("alerts") or [])
            except Exception:
                seam_length_alerts = []

        # Computed decorative topstitch dash polylines via Rust FFI
        computed_topstitches: list[dict[str, Any]] = []
        for ts in self.spec.get("topstitches") or []:
            pid = str(ts.get("panel_id", ""))
            p_ref = panel_by_id.get(pid)
            if p_ref is None:
                continue
            try:
                res = topstitch_polylines(p_ref, ts)
                computed_topstitches.append(
                    {
                        "id": str(ts.get("id", "")),
                        "panel_id": pid,
                        "edge_name": str(ts.get("edge_name", "")),
                        "color_hex": str(res.get("color_hex") or ts.get("color_hex") or "#222222"),
                        "dash_count": int(res.get("dash_count", 0)),
                        "polylines": res.get("polylines") or [],
                    }
                )
            except Exception:
                continue

        return {
            "panels": scene_panels,
            "seams": scene_seams,
            "seam_length_alerts": seam_length_alerts,
            "topstitch_polylines": computed_topstitches,
            "zippers": copy.deepcopy(self.spec.get("zippers") or []),
            "pins": copy.deepcopy(self.spec.get("pins") or []),
            "tacks": copy.deepcopy(self.spec.get("tacks") or []),
            "seam_tapes": copy.deepcopy(self.spec.get("seam_tapes") or []),
            "puckerings": copy.deepcopy(self.spec.get("puckerings") or []),
            "steam_zones": copy.deepcopy(self.spec.get("steam_zones") or []),
            "bbox": _loop_bbox(all_pts),
            "state_hash": self.state_hash(),
        }

    def get_3d_scene(self) -> dict[str, Any] | None:
        """Return latest draped 3D mesh, MD panel states, pins/tacks/zippers, avatar collider, and diagnostics."""
        if self.last_drape is None:
            return None
        panel_states: dict[str, dict[str, Any]] = {}
        for p in self.spec.get("panels", []):
            pid = str(p["id"])
            panel_states[pid] = {
                "frozen": bool(p.get("frozen", False)),
                "strengthened": bool(p.get("strengthened", False)),
                "deactivated": bool(p.get("deactivated", False)),
                "solidify_strength": float(p.get("solidify_strength", 0.0) or 0.0),
                "thickness_mm": float(p.get("thickness_mm", 1.0) or 1.0),
            }
        return {
            "vertices": self.last_drape.get("vertices", []),
            "triangles": self.last_drape.get("triangles", []),
            "panel_ids": self.last_drape.get("panel_ids", []),
            "panel_vertex_offsets": self.last_drape.get("panel_vertex_offsets", {}),
            "panel_states": panel_states,
            "strain_per_vertex": self.last_drape.get("strain_per_vertex", []),
            "avatar_mesh": self.last_drape.get("avatar_mesh"),
            "avatar_obj_loaded": bool(self.avatar_obj_text),
            "pins": copy.deepcopy(self.spec.get("pins") or []),
            "tacks": copy.deepcopy(self.spec.get("tacks") or []),
            "zippers": copy.deepcopy(self.spec.get("zippers") or []),
            "diagnostics": self.last_drape.get("diagnostics"),
            "report": self.last_drape.get("report"),
            "solver_paradigm": self.last_drape.get("solver_paradigm"),
            "state_hash": self.last_drape.get("state_hash"),
        }


__all__ = ["GarmentProject", "MRPROJ_FORMAT", "MRPROJ_VERSION", "parse_obj_mesh"]

"""GarmentProject document model, `.mrproj` persistence, and 2D/3D scene builders.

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
from ..native import compute_cut_loop
from .history import HistoryStack, canonical_state_hash

MRPROJ_FORMAT = "mrelay_garment_project"
MRPROJ_VERSION = "1.0"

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
    """Stateful garment CAD + simulation document tracking stages 1–7, history, and 2D/3D scenes."""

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
        self.spec["avatar"] = {
            "profile": self.profile,
            "size": str(self.spec.get("size") or (self.spec.get("avatar") or {}).get("size") or "M"),
            "measurements": self.body.to_dict(),
        }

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
    ) -> GarmentProject:
        """Wrap an existing GarmentSpecV2 dict inside a GarmentProject."""
        return cls(
            spec=spec,
            body=body,
            profile=profile,
            active_stage=2,
            initial_label=f"Load spec '{spec.get('name', 'unnamed')}'",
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
        """Build the procedural humanoid collider mesh matching `(self.profile, self.body)`."""
        return build_procedural_avatar(profile=self.profile, body=self.body)

    def to_mrproj_dict(self) -> dict[str, Any]:
        """Serialize the complete GarmentProject to a self-contained `.mrproj` JSON dict."""
        self.metadata["updated_at"] = datetime.now(timezone.utc).isoformat()
        payload: dict[str, Any] = {
            "format": MRPROJ_FORMAT,
            "format_version": MRPROJ_VERSION,
            "active_stage": self.active_stage,
            "profile": self.profile,
            "body": self.body.to_dict(),
            "spec": copy.deepcopy(self.spec),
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
    def load_mrproj(cls, path: str | Path) -> GarmentProject:
        """Load a GarmentProject from a `.mrproj` JSON file on disk."""
        in_path = Path(path)
        data = json.loads(in_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or "spec" not in data:
            raise ValueError(f"Invalid .mrproj file at {in_path}: missing 'spec' field.")
        profile = str(data.get("profile") or data["spec"].get("profile") or "womens_bunka")
        body = (
            BodyMeasurements.from_dict(data["body"])
            if isinstance(data.get("body"), dict)
            else None
        )
        hist = HistoryStack.from_dict(data["history"]) if isinstance(data.get("history"), dict) else None
        return cls(
            spec=data["spec"],
            body=body,
            profile=profile,
            history=hist,
            last_drape=data.get("last_drape"),
            active_stage=int(data.get("active_stage", 2)),
            metadata=data.get("metadata"),
        )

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
        """Return normalized 2D B-Rep geometry per panel (including cut loops via Rust FFI) and color-indexed seams."""
        scene_panels: list[dict[str, Any]] = []
        all_pts: list[list[float]] = []

        for idx, p in enumerate(self.spec.get("panels", [])):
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
                    "id": str(p["id"]),
                    "index": idx,
                    "fabric": str(p.get("fabric", "")),
                    "layer": int(p.get("layer", 0)),
                    "grain_deg": float(p.get("grain_deg", 0.0)),
                    "particle_distance_mm": float(p.get("particle_distance_mm", 20.0)),
                    "mesh_mode": str(p.get("mesh_mode", "tri")),
                    "seam_allowance_default_mm": float(p.get("seam_allowance_default_mm", 0.0) or 0.0),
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
        for s_idx, s in enumerate(self.spec.get("seams", [])):
            scene_seams.append(
                {
                    "id": str(s["id"]),
                    "color_index": s_idx % len(_SEAM_PALETTE),
                    "color_hex": _SEAM_PALETTE[s_idx % len(_SEAM_PALETTE)],
                    "side_m": copy.deepcopy(s.get("side_m") or []),
                    "side_n": copy.deepcopy(s.get("side_n") or []),
                    "seam_type": str(s.get("seam_type", "flat")),
                    "reverse": str(s.get("reverse", "auto")),
                    "anchors": copy.deepcopy(s.get("anchors") or []),
                    "weld": bool(s.get("weld", True)),
                }
            )

        return {
            "panels": scene_panels,
            "seams": scene_seams,
            "bbox": _loop_bbox(all_pts),
            "state_hash": self.state_hash(),
        }

    def get_3d_scene(self) -> dict[str, Any] | None:
        """Return latest draped 3D mesh, per-vertex strain, avatar collider, and diagnostics (or None if undraped)."""
        if self.last_drape is None:
            return None
        return {
            "vertices": self.last_drape.get("vertices", []),
            "triangles": self.last_drape.get("triangles", []),
            "panel_ids": self.last_drape.get("panel_ids", []),
            "panel_vertex_offsets": self.last_drape.get("panel_vertex_offsets", {}),
            "strain_per_vertex": self.last_drape.get("strain_per_vertex", []),
            "avatar_mesh": self.last_drape.get("avatar_mesh"),
            "diagnostics": self.last_drape.get("diagnostics"),
            "report": self.last_drape.get("report"),
            "solver_paradigm": self.last_drape.get("solver_paradigm"),
            "state_hash": self.last_drape.get("state_hash"),
        }


__all__ = ["GarmentProject", "MRPROJ_FORMAT", "MRPROJ_VERSION"]

"""Backward-compatibility bridge translating legacy MRelay `school.json` / `maid.json` to Garment IR v2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..blocks import (
    BodyMeasurements,
    draft_bodice_back,
    draft_bodice_front,
    draft_collar,
    draft_pleated_skirt_panel,
    draft_raglan_sleeve,
)
from ..fabrics import legacy_cloth_v1_to_v2


def load_legacy_tailor_json(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Legacy MRelay garment JSON not found: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _legacy_size_to_body(size: dict[str, Any] | None) -> BodyMeasurements:
    if not size:
        return BodyMeasurements()
    return BodyMeasurements(
        bust=float(size.get("bust", 0.88)),
        waist=float(size.get("waist", 0.68)),
        hip=float(size.get("hip", 0.94)),
        shoulder_width=float(size.get("back width", 0.39)),
        back_length=float(size.get("back length", 0.39)),
        front_length=float(size.get("front length", 0.42)),
        waist_height=float(size.get("waist height", 1.05)),
        hip_depth=float(size.get("hip depth", 0.21)),
        arm_length=float(size.get("arm length", 0.50)),
        upper_arm=float(size.get("upper arm", 0.27)),
        wrist=float(size.get("wrist", 0.15)),
        head=float(size.get("head", 0.54)),
    )


def legacy_tailor_to_spec_v2(
    legacy_doc: dict[str, Any],
    name: str = "legacy_garment",
    particle_distance_override_mm: float | None = None,
) -> dict[str, Any]:
    """Translate a legacy MRelay Tailor recipe (`school.json`, `maid.json`) to valid Garment IR v2.

    Preserves legacy `size`, `mesh` spacing, `cloths` physical parameters (via `legacy_cloth_v1_to_v2`),
    layer assignments (`layers`), and drafting commands (`bodice`, `sleeve`, `collar`, `skirt`).
    """
    body = _legacy_size_to_body(legacy_doc.get("size"))
    pd_mm = (
        particle_distance_override_mm
        if particle_distance_override_mm is not None
        else max(10.0, float(legacy_doc.get("mesh", 0.014)) * 1000.0)
    )

    # Translate legacy `cloths` map (`young`, `bend`, `density`, ...) -> FabricPhysicsV2
    fabrics_v2: dict[str, dict[str, Any]] = {}
    for cname, cdict in (legacy_doc.get("cloths") or {}).items():
        if not isinstance(cdict, dict):
            continue
        young = float(cdict.get("young", 3000.0))
        bend = float(cdict.get("bend", 5.0))
        fabrics_v2[cname] = legacy_cloth_v1_to_v2(
            {
                "stretch_stiffness": young / 12.0,
                "shear_stiffness": young / 30.0,
                "bend_stiffness": max(1e-4, bend * 0.002),
                "density": float(cdict.get("density", 0.18)),
                "damping": float(cdict.get("damping", 0.08)),
                "thickness": float(cdict.get("thickness", 0.0005)),
            },
            name=cname,
        )

    default_fabric = next(iter(fabrics_v2.keys()), "cotton_poplin")
    panels: list[dict[str, Any]] = []
    seams: list[dict[str, Any]] = []
    draft_ops = legacy_doc.get("draft") or []

    has_bodice = False
    has_skirt = False
    has_collar = False
    has_sleeve = False
    skirt_pleats = 8
    skirt_len = 0.40
    bodice_fabric = default_fabric
    skirt_fabric = default_fabric
    collar_fabric = default_fabric
    sleeve_fabric = default_fabric

    for op in draft_ops:
        if not isinstance(op, dict):
            continue
        kind = op.get("do", "")
        if kind == "bodice":
            has_bodice = True
            bodice_fabric = op.get("cloth", default_fabric)
        elif kind == "skirt":
            has_skirt = True
            skirt_pleats = max(2, min(12, int(op.get("pleats", 8))))
            skirt_len = float(op.get("long", 0.40))
            skirt_fabric = op.get("cloth", default_fabric)
        elif kind == "collar":
            has_collar = True
            collar_fabric = op.get("cloth", default_fabric)
        elif kind == "sleeve":
            has_sleeve = True
            sleeve_fabric = op.get("cloth", default_fabric)

    # Also detect declarative components from `panels` and `layers` (e.g. `maid.json`)
    legacy_layers = legacy_doc.get("layers") or []
    declared_names = [
        str(k).lower() for k in (legacy_doc.get("panels") or {}).keys()
    ] + [
        str(item).lower()
        for grp in legacy_layers
        if isinstance(grp, list)
        for item in grp
    ]
    if any("skirt" in n for n in declared_names):
        has_skirt = True
    if any("collar" in n for n in declared_names):
        has_collar = True
    if any("sleeve" in n or "puff" in n for n in declared_names):
        has_sleeve = True
    if not draft_ops:
        has_bodice = True
        has_skirt = True
        has_collar = True
        has_sleeve = True

    if has_bodice:
        panels.append(
            draft_bodice_front(
                "legacy_bodice_front",
                body=body,
                profile="stylized_anime",
                fabric=bodice_fabric if bodice_fabric in fabrics_v2 else default_fabric,
                layer=0,
                particle_distance_mm=pd_mm,
            )
        )
        panels.append(
            draft_bodice_back(
                "legacy_bodice_back",
                body=body,
                profile="stylized_anime",
                fabric=bodice_fabric if bodice_fabric in fabrics_v2 else default_fabric,
                layer=0,
                particle_distance_mm=pd_mm,
            )
        )
        seams.extend(
            [
                {
                    "id": "legacy_side_right",
                    "side_m": [{"panel": "legacy_bodice_front", "edge": "side_right"}],
                    "side_n": [{"panel": "legacy_bodice_back", "edge": "side_right"}],
                    "reverse": "reversed",
                    "seam_type": "flat",
                    "weld": True,
                    "add_bend_across_weld": True,
                },
                {
                    "id": "legacy_side_left",
                    "side_m": [{"panel": "legacy_bodice_front", "edge": "side_left"}],
                    "side_n": [{"panel": "legacy_bodice_back", "edge": "side_left"}],
                    "reverse": "reversed",
                    "seam_type": "flat",
                    "weld": True,
                    "add_bend_across_weld": True,
                },
                {
                    "id": "legacy_shoulder_right",
                    "side_m": [{"panel": "legacy_bodice_front", "edge": "shoulder_right"}],
                    "side_n": [{"panel": "legacy_bodice_back", "edge": "shoulder_right"}],
                    "reverse": "reversed",
                    "seam_type": "flat",
                    "weld": True,
                    "add_bend_across_weld": True,
                },
                {
                    "id": "legacy_shoulder_left",
                    "side_m": [{"panel": "legacy_bodice_front", "edge": "shoulder_left"}],
                    "side_n": [{"panel": "legacy_bodice_back", "edge": "shoulder_left"}],
                    "reverse": "reversed",
                    "seam_type": "flat",
                    "weld": True,
                    "add_bend_across_weld": True,
                },
            ]
        )

    if has_skirt:
        s_fab = skirt_fabric if skirt_fabric in fabrics_v2 else default_fabric
        panels.append(
            draft_pleated_skirt_panel(
                "legacy_skirt_front",
                waist_span_m=body.waist * 0.52,
                length_m=skirt_len,
                pleat_type="knife",
                pleat_count=max(2, skirt_pleats // 2),
                pleat_depth_m=0.025,
                fabric=s_fab,
                layer=1 if legacy_layers else 0,
                particle_distance_mm=pd_mm,
                theta_deg=0.0,
            )
        )
        panels.append(
            draft_pleated_skirt_panel(
                "legacy_skirt_back",
                waist_span_m=body.waist * 0.52,
                length_m=skirt_len,
                pleat_type="knife",
                pleat_count=max(2, skirt_pleats // 2),
                pleat_depth_m=0.025,
                fabric=s_fab,
                layer=1 if legacy_layers else 0,
                particle_distance_mm=pd_mm,
                theta_deg=180.0,
            )
        )
        seams.extend(
            [
                {
                    "id": "legacy_skirt_side_right",
                    "side_m": [{"panel": "legacy_skirt_front", "edge": "side_right"}],
                    "side_n": [{"panel": "legacy_skirt_back", "edge": "side_left"}],
                    "reverse": "reversed",
                    "seam_type": "flat",
                    "weld": True,
                    "add_bend_across_weld": True,
                },
                {
                    "id": "legacy_skirt_side_left",
                    "side_m": [{"panel": "legacy_skirt_front", "edge": "side_left"}],
                    "side_n": [{"panel": "legacy_skirt_back", "edge": "side_right"}],
                    "reverse": "reversed",
                    "seam_type": "flat",
                    "weld": True,
                    "add_bend_across_weld": True,
                },
            ]
        )

    if has_collar:
        c_fab = collar_fabric if collar_fabric in fabrics_v2 else default_fabric
        panels.append(
            draft_collar("sailor", "legacy_collar", body=body, fabric=c_fab, layer=1, particle_distance_mm=pd_mm)
        )

    if has_sleeve:
        sl_fab = sleeve_fabric if sleeve_fabric in fabrics_v2 else default_fabric
        panels.append(
            draft_raglan_sleeve("left", body=body, profile="stylized_anime", fabric=sl_fab, layer=0, particle_distance_mm=pd_mm)
        )

    # Extra outer apron layer for multi-layer legacy recipes like `maid.json`
    if len(legacy_layers) >= 2:
        panels.append(
            draft_pleated_skirt_panel(
                "legacy_apron_outer",
                waist_span_m=body.waist * 0.48,
                length_m=skirt_len * 0.85,
                pleat_type="box",
                pleat_count=3,
                pleat_depth_m=0.02,
                fabric=default_fabric,
                layer=2,
                particle_distance_mm=pd_mm,
                theta_deg=0.0,
            )
        )

    return {
        "schema_version": "2.0",
        "name": name,
        "profile": "stylized_anime",
        "legacy_metadata": {
            "draft_op_count": len(draft_ops),
            "legacy_cloth_names": sorted(fabrics_v2.keys()),
            "legacy_layer_groups": len(legacy_layers),
            "legacy_mesh_m": legacy_doc.get("mesh"),
        },
        "fabrics": fabrics_v2,
        "panels": panels,
        "seams": seams,
        "elastics": [],
        "solver": {
            "frames": 8,
            "two_stage_weld": True,
            "substeps": 4,
            "gs_iters": 4,
            "jacobi_iters": 1,
            "post_collision_passes": 4 + len(legacy_layers),
            "polish_passes": 2,
            "layer_shock": 5.0,
            "deflate_offset_m": 0.008,
        },
    }

"""Landmark-resolving compiler mapping `DesignIntent` to canonical 7-stage `CommandBus` plans.

Strict DAG Layer L3 (`agent`): imports only from `catalog/`, `document/`, `.nl_parser`, and stdlib.
Zero imports from `server/`, `studio/`, `harness/`, or `blocks.py`.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

from ..catalog.garments import OUTFIT_TEMPLATES, build_template_garment
from ..document.project import GarmentProject
from .nl_parser import DesignIntent

STAGE_NAMES: dict[int, str] = {
    1: "Avatar & Size",
    2: "2D Block / Import",
    3: "2D Pattern Styling",
    4: "Sewing & Arrange",
    5: "Fabric & Drape",
    6: "Fit Inspection",
    7: "Grade & Export",
}

# Canonical panel schemas per outfit template (exact match to catalog/garments.py)
_TEMPLATE_PANEL_EDGES: dict[str, dict[str, list[str]]] = {
    "bodice_shirt": {
        "bodice_front": ["waist", "side_right", "armhole_right", "shoulder_right", "neckline", "shoulder_left", "armhole_left", "side_left"],
        "bodice_back": ["waist", "side_left", "armhole_left", "shoulder_left", "neckline", "shoulder_right", "armhole_right", "side_right"],
    },
    "tailored_jacket": {
        "jacket_front": ["waist", "side_right", "armhole_right", "shoulder_right", "neckline", "shoulder_left", "armhole_left", "side_left"],
        "jacket_back": ["waist", "side_left", "armhole_left", "shoulder_left", "neckline", "shoulder_right", "armhole_right", "side_right"],
        "jacket_lapel_collar": ["neck_attach", "outer_edge"],
        "jacket_top_sleeve_left": ["cuff", "elbow_back", "cap", "elbow_front"],
        "jacket_under_sleeve_left": ["cuff", "elbow_front", "underarm_cap", "elbow_back"],
        "jacket_top_sleeve_right": ["cuff", "elbow_back", "cap", "elbow_front"],
        "jacket_under_sleeve_right": ["cuff", "elbow_front", "underarm_cap", "elbow_back"],
    },
    "trousers": {
        "trouser_front_left": ["outseam", "waist", "crotch_fly", "inseam", "hem"],
        "trouser_back_left": ["hem", "inseam", "crotch_seat", "waist", "outseam"],
        "trouser_front_right": ["hem", "inseam", "crotch_fly", "waist", "outseam"],
        "trouser_back_right": ["outseam", "waist", "crotch_seat", "inseam", "hem"],
    },
    "pleated_skirt": {
        "skirt_front": ["hem", "side_right", "waist", "side_left"],
        "skirt_back": ["hem", "side_right", "waist", "side_left"],
    },
    "a_line_dress": {
        "bodice_front": ["waist", "side_right", "armhole_right", "shoulder_right", "neckline", "shoulder_left", "armhole_left", "side_left"],
        "bodice_back": ["waist", "side_left", "armhole_left", "shoulder_left", "neckline", "shoulder_right", "armhole_right", "side_right"],
        "skirt_front": ["hem", "side_right", "waist", "side_left"],
        "skirt_back": ["hem", "side_right", "waist", "side_left"],
    },
    "jacket_and_shirt": {
        "shirt_front": ["waist", "side_right", "armhole_right", "shoulder_right", "neckline", "shoulder_left", "armhole_left", "side_left"],
        "shirt_back": ["waist", "side_left", "armhole_left", "shoulder_left", "neckline", "shoulder_right", "armhole_right", "side_right"],
        "jacket_front": ["waist", "side_right", "armhole_right", "shoulder_right", "neckline", "shoulder_left", "armhole_left", "side_left"],
        "jacket_back": ["waist", "side_left", "armhole_left", "shoulder_left", "neckline", "shoulder_right", "armhole_right", "side_right"],
        "jacket_lining_back": ["waist", "side_left", "armhole_left", "shoulder_left", "neckline", "shoulder_right", "armhole_right", "side_right"],
        "jacket_lapel_collar": ["neck_attach", "outer_edge"],
        "jacket_top_sleeve_left": ["cuff", "elbow_back", "cap", "elbow_front"],
        "jacket_under_sleeve_left": ["cuff", "elbow_front", "underarm_cap", "elbow_back"],
    },
}

# Pocket placement normalized coordinates matching draft_bodice_front:
# -x (u < 0.5) is side_left / armhole_left; +x (u > 0.5) is side_right / armhole_right.
_POCKET_LANDMARK_UV: dict[str, tuple[float, float]] = {
    "chest_left": (0.28, 0.64),
    "chest_right": (0.72, 0.64),
    "hip_left": (0.28, 0.28),
    "hip_right": (0.72, 0.28),
    "center": (0.50, 0.60),
    "bodice_front": (0.28, 0.64),
}


@dataclass
class CompiledPlan:
    """Ordered sequence of validated `CommandBus` commands tagged with MD/CLO Stages 1-7."""

    prompt: str
    intent: DesignIntent
    commands: list[dict[str, Any]] = field(default_factory=list)
    stages: list[int] = field(default_factory=list)
    explanations: list[str] = field(default_factory=list)

    def add_step(self, command: dict[str, Any], stage: int, explanation: str) -> None:
        self.commands.append(copy.deepcopy(command))
        self.stages.append(int(stage))
        self.explanations.append(str(explanation))

    def unique_stages(self) -> list[int]:
        seen: list[int] = []
        for s in self.stages:
            if s not in seen:
                seen.append(s)
        return seen

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "intent": self.intent.to_dict(),
            "commands": copy.deepcopy(self.commands),
            "stages": list(self.stages),
            "explanations": list(self.explanations),
            "steps": [
                {
                    "stage": s,
                    "stage_name": STAGE_NAMES.get(s, f"Stage {s}"),
                    "explanation": exp,
                    "command": copy.deepcopy(cmd),
                }
                for cmd, s, exp in zip(self.commands, self.stages, self.explanations)
            ],
        }


def _normalize_measurement_overrides(measurements_cm: dict[str, float]) -> dict[str, Any]:
    """Translate user-friendly cm measurement keys into valid `resolve_measurements` overrides."""
    if not measurements_cm:
        return {}
    out: dict[str, Any] = {"unit": "cm"}
    for key, val in measurements_cm.items():
        k = str(key).strip().lower()
        if k == "length":
            out["front_length"] = float(val)
            out["back_length"] = max(20.0, round(float(val) - 2.0, 2))
        else:
            out[k] = float(val)
    return out


def resolve_panel_landmark(
    landmark: str,
    panel_ids: list[str],
) -> str:
    """Resolve a human tailoring landmark (e.g. `bodice_front`, `chest_left`, `skirt`) to a concrete panel ID."""
    if not panel_ids:
        return "bodice_front"
    lm = str(landmark or "bodice_front").strip().lower()
    if lm in panel_ids:
        return lm
    # Case-insensitive exact match
    by_lower = {pid.lower(): pid for pid in panel_ids}
    if lm in by_lower:
        return by_lower[lm]

    if lm in ("bodice_front", "front", "chest", "chest_left", "chest_right", "hip_left", "hip_right", "neckline", "armhole", "waist"):
        for preferred in ("jacket_front", "bodice_front", "shirt_front", "blouse_front", "skirt_front", "trouser_front_left"):
            if preferred in by_lower:
                return by_lower[preferred]
        for pid in panel_ids:
            if "front" in pid.lower() and "pocket" not in pid.lower():
                return pid
        return panel_ids[0]

    if lm in ("bodice_back", "back"):
        for preferred in ("jacket_back", "bodice_back", "shirt_back", "blouse_back", "skirt_back", "trouser_back_left"):
            if preferred in by_lower:
                return by_lower[preferred]
        for pid in panel_ids:
            if "back" in pid.lower() and "lining" not in pid.lower():
                return pid
        return panel_ids[-1]

    if lm in ("skirt", "skirt_front", "hem"):
        for preferred in ("skirt_front", "blouse_peplum", "jacket_front", "bodice_front"):
            if preferred in by_lower:
                return by_lower[preferred]
        for pid in panel_ids:
            if "skirt" in pid.lower():
                return pid
        return panel_ids[0]

    if lm in ("trouser", "trousers", "leg_left", "trouser_front"):
        for preferred in ("trouser_front_left", "trouser_front_right"):
            if preferred in by_lower:
                return by_lower[preferred]
        for pid in panel_ids:
            if "trouser" in pid.lower():
                return pid
        return panel_ids[0]

    if lm in ("sleeve", "sleeve_left"):
        for pid in panel_ids:
            if "sleeve" in pid.lower() and "left" in pid.lower():
                return pid
        for pid in panel_ids:
            if "sleeve" in pid.lower():
                return pid

    if lm in ("collar",):
        for pid in panel_ids:
            if "collar" in pid.lower():
                return pid

    return panel_ids[0]


def resolve_edge_landmark(
    edge_landmark: str,
    available_edges: list[str],
) -> str:
    """Resolve a human edge landmark (`armhole`, `shoulder`, `side`, `hem`, `waist`, `neckline`) to a real named edge."""
    if not available_edges:
        return str(edge_landmark or "waist")
    lm = str(edge_landmark or "").strip().lower()
    if lm in available_edges:
        return lm
    by_lower = {e.lower(): e for e in available_edges}
    if lm in by_lower:
        return by_lower[lm]

    synonyms: dict[str, tuple[str, ...]] = {
        "armhole": ("armhole_left", "armhole_right", "cap"),
        "shoulder": ("shoulder_left", "shoulder_right"),
        "side": ("side_right", "side_left", "outseam"),
        "hem": ("hem", "waist", "cuff"),
        "waist": ("waist", "hem"),
        "neckline": ("neckline", "neck_attach"),
        "crotch": ("crotch_fly", "crotch_seat"),
    }
    for cand in synonyms.get(lm, ()):
        if cand in by_lower:
            return by_lower[cand]
    for e in available_edges:
        if lm and lm in e.lower():
            return e
    return available_edges[0]


def _planned_panel_context(
    intent: DesignIntent,
    project: GarmentProject | None,
) -> tuple[list[str], dict[str, list[str]], dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Return `(panel_ids, edges_by_panel, panels_by_id, seams)` reflecting the state after Stage 2."""
    if intent.template and intent.template in OUTFIT_TEMPLATES:
        edge_map = {k: list(v) for k, v in _TEMPLATE_PANEL_EDGES[intent.template].items()}
        panel_ids = list(edge_map.keys())
        # Lazily compute exact geometry only when styling ops need real bbox coordinates
        panels_by_id: dict[str, dict[str, Any]] = {}
        seams: list[dict[str, Any]] = []
        if intent.styling_ops or intent.md_ops:
            spec = build_template_garment(
                template=intent.template,
                profile=intent.profile or (project.profile if project else "womens_bunka"),
                size=intent.size_code or "M",
            )
            panels_by_id = {p["id"]: p for p in spec.get("panels", [])}
            seams = list(spec.get("seams", []))
        return panel_ids, edge_map, panels_by_id, seams

    if project is not None and project.spec.get("panels"):
        panels = project.spec["panels"]
        panel_ids = [str(p["id"]) for p in panels]
        edge_map = {str(p["id"]): [str(e["name"]) for e in p.get("named_edges", [])] for p in panels}
        panels_by_id = {str(p["id"]): p for p in panels}
        seams = list(project.spec.get("seams", []))
        return panel_ids, edge_map, panels_by_id, seams

    # Fallback default bodice_shirt layout
    edge_map = {k: list(v) for k, v in _TEMPLATE_PANEL_EDGES["bodice_shirt"].items()}
    return list(edge_map.keys()), edge_map, {}, []


def _panel_bbox(panel: dict[str, Any] | None) -> tuple[float, float, float, float]:
    if panel and panel.get("outer_loop"):
        xs = [float(pt[0]) for pt in panel["outer_loop"]]
        ys = [float(pt[1]) for pt in panel["outer_loop"]]
        return min(xs), max(xs), min(ys), max(ys)
    return -0.22, 0.22, 0.0, 0.42


def _resolve_walk_pair(
    edge_landmark: str | None,
    panel_ids: list[str],
    edges_by_panel: dict[str, list[str]],
    seams: list[dict[str, Any]],
    added_collar: tuple[str, str] | None,
) -> tuple[str, str, str, str]:
    """Choose a valid `(panel_a, edge_a, panel_b, edge_b)` pair for `walk_edges` without raw indices."""
    lm = (edge_landmark or "").lower()

    # If a collar was just added in this plan and neckline/collar walking is requested, walk neckline <-> neck_attach
    if added_collar is not None and lm in ("", "neckline", "collar"):
        col_id, front_id = added_collar
        if "neckline" in edges_by_panel.get(front_id, []):
            return front_id, "neckline", col_id, "neck_attach"

    # Search existing seams matching the landmark first
    for s in seams:
        sm = (s.get("side_m") or [{}])[0]
        sn = (s.get("side_n") or [{}])[0]
        pa, ea = str(sm.get("panel", "")), str(sm.get("edge", ""))
        pb, eb = str(sn.get("panel", "")), str(sn.get("edge", ""))
        if not (pa and ea and pb and eb):
            continue
        if pa not in edges_by_panel or pb not in edges_by_panel:
            continue
        if sm.get("target", "boundary_edge") != "boundary_edge" or sn.get("target", "boundary_edge") != "boundary_edge":
            continue
        if not lm or lm in ea.lower() or lm in eb.lower():
            return pa, ea, pb, eb

    # Fallback: pick front/back side or neckline/collar pair from planned panel edges
    front = resolve_panel_landmark("bodice_front", panel_ids)
    back = resolve_panel_landmark("bodice_back", panel_ids)
    if front != back:
        ea = resolve_edge_landmark(lm or "side_right", edges_by_panel.get(front, []))
        eb = resolve_edge_landmark(lm or "side_right", edges_by_panel.get(back, []))
        return front, ea, back, eb

    # Last resort: first two panels
    if len(panel_ids) >= 2:
        pa, pb = panel_ids[0], panel_ids[1]
        ea = resolve_edge_landmark(lm or "side_right", edges_by_panel.get(pa, []))
        eb = resolve_edge_landmark(lm or "side_right", edges_by_panel.get(pb, []))
        return pa, ea, pb, eb

    p0 = panel_ids[0]
    e0 = (edges_by_panel.get(p0) or ["waist"])[0]
    return p0, e0, p0, e0


def compile_intent(
    intent: DesignIntent,
    project: GarmentProject | None = None,
    output_dir: str | None = None,
) -> CompiledPlan:
    """Compile a `DesignIntent` into a stage-tagged, executable `CompiledPlan` of `CommandBus` commands."""
    plan = CompiledPlan(prompt=intent.raw_prompt, intent=copy.deepcopy(intent))
    is_zh = intent.language == "zh"

    # Stage 6 Undo / Redo short-circuit when purely navigation
    if intent.undo_steps > 0:
        for step_i in range(intent.undo_steps):
            plan.add_step(
                {"type": "undo"},
                stage=6,
                explanation=(f"撤销第 {step_i + 1} 步操作" if is_zh else f"Undo step {step_i + 1}"),
            )
    if intent.redo_steps > 0:
        for step_i in range(intent.redo_steps):
            plan.add_step(
                {"type": "redo"},
                stage=6,
                explanation=(f"重做第 {step_i + 1} 步操作" if is_zh else f"Redo step {step_i + 1}"),
            )
    if (intent.undo_steps > 0 or intent.redo_steps > 0) and not any(
        (
            intent.template,
            intent.fit_adjustments,
            intent.components,
            intent.styling_ops,
            intent.seam_allowance_mm is not None,
            intent.notches,
            intent.fabric,
            intent.run_drape,
            intent.run_diagnostics,
            intent.grade_sizes,
            intent.export_formats,
            intent.md_ops,
            intent.pack_uvs,
            intent.export_3d_assets,
            intent.neckline_style,
        )
    ):
        return plan

    meas_overrides = _normalize_measurement_overrides(intent.measurements_cm)
    resolved_profile = intent.profile or (project.profile if project is not None else "womens_bunka")
    resolved_size = intent.size_code or (
        str(project.spec.get("size", "M")) if (project is not None and not intent.template) else "M"
    )

    # ------------------------------------------------------------------
    # Stage 1: Avatar & Size
    # ------------------------------------------------------------------
    if intent.profile or intent.size_code or meas_overrides:
        avatar_cmd: dict[str, Any] = {
            "type": "set_avatar",
            "profile": resolved_profile,
            "size": resolved_size,
        }
        if meas_overrides:
            avatar_cmd["measurements"] = meas_overrides
        plan.add_step(
            avatar_cmd,
            stage=1,
            explanation=(
                f"设置人台体型 ({resolved_profile}) 与尺码 {resolved_size}"
                if is_zh
                else f"Configure avatar profile '{resolved_profile}' and size '{resolved_size}'"
            ),
        )

    # ------------------------------------------------------------------
    # Stage 2: 2D Block / Template Creation
    # ------------------------------------------------------------------
    if intent.template:
        create_cmd: dict[str, Any] = {
            "type": "create_garment",
            "template": intent.template,
            "profile": resolved_profile,
            "size": resolved_size,
        }
        if intent.fabric:
            create_cmd["fabric"] = intent.fabric
        if meas_overrides:
            create_cmd["measurements"] = meas_overrides
        plan.add_step(
            create_cmd,
            stage=2,
            explanation=(
                f"从基础纸样模板 '{intent.template}' 生成初始 2D 裁片与缝合拓扑"
                if is_zh
                else f"Draft initial 2D pattern blocks and seams from template '{intent.template}'"
            ),
        )

    panel_ids, edges_by_panel, panels_by_id, planned_seams = _planned_panel_context(intent, project)
    added_collar_info: tuple[str, str] | None = None

    # ------------------------------------------------------------------
    # Stage 3: 2D Pattern Styling (Fit, Components, Geometry Ops, SA, Notches, Walk)
    # ------------------------------------------------------------------
    if intent.fit_adjustments:
        fit_cmd: dict[str, Any] = {"type": "adjust_fit"}
        for k in ("waist_delta_cm", "bust_delta_cm", "hip_delta_cm", "length_delta_cm", "sleeve_delta_cm"):
            if k in intent.fit_adjustments and float(intent.fit_adjustments[k]) != 0.0:
                fit_cmd[k] = float(intent.fit_adjustments[k])
        if len(fit_cmd) > 1:
            desc_parts = [f"{k}={v:+.1f}cm" for k, v in fit_cmd.items() if k != "type"]
            plan.add_step(
                fit_cmd,
                stage=3,
                explanation=(
                    f"调整合体松量与尺寸: {', '.join(desc_parts)}"
                    if is_zh
                    else f"Adjust garment fit parameters: {', '.join(desc_parts)}"
                ),
            )

    for comp in intent.components:
        ctype = str(comp.get("component", "")).lower()

        if ctype == "patch_pocket":
            target_panel = resolve_panel_landmark(comp.get("target_landmark", "bodice_front"), panel_ids)
            side = str(comp.get("side", "left"))
            lm = str(comp.get("landmark", f"chest_{side}"))
            cu, cv = _POCKET_LANDMARK_UV.get(lm, (0.28 if side == "left" else 0.72, 0.64))
            w_cm = float(comp.get("width_cm", 11.0))
            h_cm = float(comp.get("height_cm", 13.0))
            pkt_id = f"{target_panel}_{side}_pocket"
            cmd = {
                "type": "add_component",
                "component": "patch_pocket",
                "target_panel": target_panel,
                "panel_id": pkt_id,
                "width_m": round(w_cm / 100.0, 4),
                "height_m": round(h_cm / 100.0, 4),
                "center_u": cu,
                "center_v": cv,
            }
            if intent.fabric:
                cmd["fabric"] = intent.fabric
            plan.add_step(
                cmd,
                stage=3,
                explanation=(
                    f"在 {target_panel} ({lm}) 添加 {w_cm:g}×{h_cm:g}cm 贴袋并自动生成 3 条内部缝合线"
                    if is_zh
                    else f"Add {w_cm:g}x{h_cm:g}cm patch pocket on {target_panel} ({lm}) with internal stitch seams"
                ),
            )
            if pkt_id not in panel_ids:
                panel_ids.append(pkt_id)
                edges_by_panel[pkt_id] = ["bottom", "right", "top", "left"]

        elif ctype == "collar":
            style = str(comp.get("style", "lapel"))
            target_panel = resolve_panel_landmark(comp.get("target_landmark", "bodice_front"), panel_ids)
            col_id = f"collar_{style}"
            cmd = {
                "type": "add_component",
                "component": "collar",
                "style": style,
                "target_panel": target_panel,
                "panel_id": col_id,
                "auto_sew": True,
            }
            if intent.fabric:
                cmd["fabric"] = intent.fabric
            plan.add_step(
                cmd,
                stage=3,
                explanation=(
                    f"为 {target_panel} 领口添加 {style} 领片并自动连接领口缝合线"
                    if is_zh
                    else f"Draft '{style}' collar and auto-sew to {target_panel}.neckline"
                ),
            )
            added_collar_info = (col_id, target_panel)
            if col_id not in panel_ids:
                panel_ids.append(col_id)
                edges_by_panel[col_id] = ["neck_attach", "outer_edge"]

        elif ctype == "sleeve":
            style = str(comp.get("style", "set_in"))
            raw_side = str(comp.get("side", "both"))
            sides = ["left", "right"] if raw_side == "both" else [raw_side]
            target_panel = resolve_panel_landmark("bodice_front", panel_ids)
            for sd in sides:
                cmd = {
                    "type": "add_component",
                    "component": "sleeve",
                    "style": style,
                    "side": sd,
                    "target_panel": target_panel,
                }
                if intent.fabric:
                    cmd["fabric"] = intent.fabric
                plan.add_step(
                    cmd,
                    stage=3,
                    explanation=(
                        f"添加 {sd} 侧 {style} 袖片"
                        if is_zh
                        else f"Add {sd} '{style}' sleeve component"
                    ),
                )

        elif ctype == "dart":
            target_panel = resolve_panel_landmark(comp.get("target_landmark", "bodice_front"), panel_ids)
            kind = str(comp.get("kind", "edge"))
            cmd = {
                "type": "add_component",
                "component": "dart",
                "kind": kind,
                "target_panel": target_panel,
            }
            if kind == "edge":
                edge_name = resolve_edge_landmark(comp.get("edge_landmark", "waist"), edges_by_panel.get(target_panel, []))
                cmd["edge_name"] = edge_name
                cmd["center_u"] = 0.5
                cmd["dart_width_m"] = round(float(comp.get("width_cm", 2.4)) / 100.0, 4)
                cmd["dart_depth_m"] = round(float(comp.get("depth_cm", 9.0)) / 100.0, 4)
            else:
                cmd["length_m"] = round(float(comp.get("depth_cm", 11.0)) / 100.0, 4)
                cmd["width_m"] = round(float(comp.get("width_cm", 2.0)) / 100.0, 4)
            plan.add_step(
                cmd,
                stage=3,
                explanation=(
                    f"在 {target_panel} 添加 {kind} 省道"
                    if is_zh
                    else f"Add {kind} dart on {target_panel}"
                ),
            )

        elif ctype == "pleats":
            target_panel = resolve_panel_landmark(comp.get("target_landmark", "skirt"), panel_ids)
            p_type = str(comp.get("pleat_type", "box"))
            p_count = int(comp.get("pleat_count", 4))
            cmd = {
                "type": "add_component",
                "component": "pleats",
                "target_panel": target_panel,
                "pleat_type": p_type,
                "pleat_count": p_count,
                "add_to_existing": True,
            }
            plan.add_step(
                cmd,
                stage=3,
                explanation=(
                    f"在 {target_panel} 上添加 {p_count} 个 {p_type} 褶折痕线"
                    if is_zh
                    else f"Add {p_count} '{p_type}' pleat crease lines onto {target_panel}"
                ),
            )

    for notch in intent.notches:
        target_panel = resolve_panel_landmark(notch.get("target_landmark", "bodice_front"), panel_ids)
        edge_name = resolve_edge_landmark(notch.get("edge_landmark", "side_right"), edges_by_panel.get(target_panel, []))
        plan.add_step(
            {
                "type": "add_notch",
                "panel_id": target_panel,
                "edge_name": edge_name,
                "t": float(notch.get("t", 0.5)),
                "shape": str(notch.get("shape", "slit")),
                "depth_mm": float(notch.get("depth_mm", 4.0)),
            },
            stage=3,
            explanation=(
                f"在 {target_panel}.{edge_name} 添加 {notch.get('shape', 'slit')} 对位剪口"
                if is_zh
                else f"Add {notch.get('shape', 'slit')} alignment notch on {target_panel}.{edge_name}"
            ),
        )

    for sop in intent.styling_ops:
        op_name = str(sop.get("op", "")).lower()

        if op_name == "cut_and_sew":
            target_panel = resolve_panel_landmark(sop.get("target_landmark", "bodice_front"), panel_ids)
            x_min, x_max, y_min, y_max = _panel_bbox(panels_by_id.get(target_panel))
            style = str(sop.get("style", "princess"))
            if style == "yoke":
                cut_y = round(y_min + 0.72 * (y_max - y_min), 5)
                cut_p0, cut_p1 = [round(x_min - 0.03, 5), cut_y], [round(x_max + 0.03, 5), cut_y]
            else:
                cut_x = round(x_min + 0.5 * (x_max - x_min), 5)
                cut_p0, cut_p1 = [cut_x, round(y_min - 0.03, 5)], [cut_x, round(y_max + 0.03, 5)]
            new_a, new_b = f"{target_panel}_a", f"{target_panel}_b"
            plan.add_step(
                {
                    "type": "edit_panel",
                    "panel_id": target_panel,
                    "op": "cut_and_sew",
                    "args": {
                        "cut_p0": cut_p0,
                        "cut_p1": cut_p1,
                        "new_id_a": new_a,
                        "new_id_b": new_b,
                        "seam_id": f"{target_panel}_{style}_seam",
                        "sew": True,
                    },
                },
                stage=3,
                explanation=(
                    f"对 {target_panel} 执行 {style} 破缝分割并自动重映射拓扑缝合"
                    if is_zh
                    else f"Apply {style} cut-and-sew split on {target_panel} with automatic seam remapping"
                ),
            )
            if target_panel in panel_ids:
                panel_ids.remove(target_panel)
            panel_ids.extend([new_a, new_b])

        elif op_name == "symmetry":
            target_panel = resolve_panel_landmark(sop.get("target_landmark", "bodice_front"), panel_ids)
            # Check if a matching right-side partner already exists
            paired_right = target_panel.replace("_left", "_right") if "_left" in target_panel else None
            if paired_right and paired_right in panel_ids and sop.get("mode") != "clone":
                plan.add_step(
                    {
                        "type": "edit_panel",
                        "panel_id": target_panel,
                        "op": "add_symmetry_link",
                        "args": {"source_panel": target_panel, "linked_panel": paired_right, "mirror_seams": True},
                    },
                    stage=3,
                    explanation=(
                        f"建立 {target_panel} 与 {paired_right} 的左右镜像对称联动"
                        if is_zh
                        else f"Link {target_panel} and {paired_right} with mirror symmetry"
                    ),
                )
            else:
                clone_id = f"{target_panel}_sym"
                plan.add_step(
                    {
                        "type": "edit_panel",
                        "panel_id": target_panel,
                        "op": "symmetric_clone",
                        "args": {"new_id": clone_id},
                    },
                    stage=3,
                    explanation=(
                        f"镜像对称克隆 {target_panel} -> {clone_id}"
                        if is_zh
                        else f"Create symmetric mirror clone {clone_id} from {target_panel}"
                    ),
                )
                panel_ids.append(clone_id)

        elif op_name == "unfold":
            target_panel = resolve_panel_landmark(sop.get("target_landmark", "bodice_front"), panel_ids)
            fold_edge = resolve_edge_landmark(sop.get("fold_edge", "side_left"), edges_by_panel.get(target_panel, []))
            plan.add_step(
                {
                    "type": "edit_panel",
                    "panel_id": target_panel,
                    "op": "unfold",
                    "args": {"fold_edge_name": fold_edge, "new_id": target_panel},
                },
                stage=3,
                explanation=(
                    f"沿 {target_panel}.{fold_edge} 对称展开裁片"
                    if is_zh
                    else f"Unfold {target_panel} across fold edge '{fold_edge}'"
                ),
            )

        elif op_name == "slash_and_spread":
            target_panel = resolve_panel_landmark(sop.get("target_landmark", "skirt"), panel_ids)
            slash_edge = resolve_edge_landmark(sop.get("edge_landmark", "hem"), edges_by_panel.get(target_panel, []))
            x_min, x_max, y_min, y_max = _panel_bbox(panels_by_id.get(target_panel))
            # Hinge sits directly on the opposite boundary edge (y_max) so rotation never self-intersects the top edge
            hinge_xy = [round(0.5 * (x_min + x_max), 5), round(y_max, 5)]
            deg = float(sop.get("amount_deg", 15.0))
            plan.add_step(
                {
                    "type": "edit_panel",
                    "panel_id": target_panel,
                    "op": "slash_and_spread",
                    "args": {
                        "slash_edge_name": slash_edge,
                        "slash_u": 0.5,
                        "hinge_xy": hinge_xy,
                        "amount": deg,
                        "mode": "pivot_angle_deg",
                    },
                },
                stage=3,
                explanation=(
                    f"沿 {target_panel}.{slash_edge} 剪开展开 {deg:g}° 扩摆"
                    if is_zh
                    else f"Slash and spread {target_panel}.{slash_edge} by {deg:g} degrees"
                ),
            )

        elif op_name == "walk_edges":
            pa, ea, pb, eb = _resolve_walk_pair(
                sop.get("edge_landmark"),
                panel_ids,
                edges_by_panel,
                planned_seams,
                added_collar_info,
            )
            true_mob = bool(sop.get("true_mobile", False))
            plan.add_step(
                {
                    "type": "walk_edges",
                    "panel_a": pa,
                    "edge_a": ea,
                    "panel_b": pb,
                    "edge_b": eb,
                    "true_mobile": true_mob,
                },
                stage=3,
                explanation=(
                    f"对 {pa}.{ea} 与 {pb}.{eb} 执行滚边验长" + ("并修顺长度" if true_mob else "")
                    if is_zh
                    else f"Walk and compare edge lengths {pa}.{ea} vs {pb}.{eb}" + (" with truing" if true_mob else "")
                ),
            )

    if intent.seam_allowance_mm is not None:
        sa_mm = float(intent.seam_allowance_mm)
        plan.add_step(
            {
                "type": "set_seam_allowance",
                "panel_ids": "*",
                "default_mm": sa_mm,
            },
            stage=3,
            explanation=(
                f"为全部裁片添加 {sa_mm:g}mm 标准缝份并生成 Cut/Sew 双轮廓"
                if is_zh
                else f"Set {sa_mm:g}mm seam allowance across all panels and compute Cut/Sew loops"
            ),
        )

    # Track whether pleats/internal lines were added in this plan
    panels_with_new_lines: set[str] = set()
    for comp in intent.components:
        if str(comp.get("component", "")).lower() == "pleats":
            panels_with_new_lines.add(resolve_panel_landmark(comp.get("target_landmark", "skirt"), panel_ids))

    # Stage 3 MD geometry/fold/layer ops + optional neckline detailing
    if intent.neckline_style in ("v_neck", "scoop"):
        front_pid = resolve_panel_landmark("bodice_front", panel_ids)
        neck_edge = resolve_edge_landmark("neckline", edges_by_panel.get(front_pid, []))
        plan.add_step(
            {
                "type": "manage_topstitch",
                "op": "add",
                "panel_id": front_pid,
                "edge_name": neck_edge,
                "offset_mm": 4.0,
                "stitch_length_mm": 3.0,
                "rows": 1,
            },
            stage=4,
            explanation=(
                f"按 {intent.neckline_style} 领口造型为 {front_pid}.{neck_edge} 添加领口压线饰边"
                if is_zh
                else f"Apply {intent.neckline_style} neckline finish topstitch on {front_pid}.{neck_edge}"
            ),
        )

    for mop in intent.md_ops:
        op_kind = str(mop.get("op", "")).lower()

        if op_kind == "internal_fold":
            target_panel = resolve_panel_landmark(mop.get("target_landmark", "bodice_front"), panel_ids)
            angle = float(mop.get("fold_angle_deg", 150.0))
            strength = float(mop.get("fold_strength", 25.0))
            p_obj = panels_by_id.get(target_panel)
            has_existing_lines = bool((p_obj or {}).get("internal_lines")) or (target_panel in panels_with_new_lines)
            if has_existing_lines:
                plan.add_step(
                    {
                        "type": "set_internal_fold",
                        "panel_id": target_panel,
                        "line_index": 0,
                        "fold_angle_deg": angle,
                        "fold_strength": strength,
                    },
                    stage=3,
                    explanation=(
                        f"设置 {target_panel} 内部折痕角为 {angle:g}° (强度 {strength:g})"
                        if is_zh
                        else f"Set internal fold angle on {target_panel} to {angle:g} deg (strength {strength:g})"
                    ),
                )
            else:
                x_min, x_max, y_min, y_max = _panel_bbox(p_obj)
                cx = round(0.5 * (x_min + x_max), 5)
                y0 = round(y_min + 0.15 * (y_max - y_min), 5)
                y1 = round(y_min + 0.85 * (y_max - y_min), 5)
                line_id = f"{target_panel}_fold_1"
                plan.add_step(
                    {
                        "type": "edit_panel",
                        "panel_id": target_panel,
                        "op": "add_internal_line",
                        "args": {
                            "id": line_id,
                            "points_2d": [[cx, y0], [cx, y1]],
                            "fold_angle_deg": angle,
                            "fold_strength": strength,
                        },
                    },
                    stage=3,
                    explanation=(
                        f"在 {target_panel} 创建内部折痕线 {line_id}"
                        if is_zh
                        else f"Create internal fold line {line_id} on {target_panel}"
                    ),
                )
                plan.add_step(
                    {
                        "type": "set_internal_fold",
                        "panel_id": target_panel,
                        "line_name": line_id,
                        "fold_angle_deg": angle,
                        "fold_strength": strength,
                    },
                    stage=3,
                    explanation=(
                        f"设置 {target_panel}:{line_id} 折角为 {angle:g}°"
                        if is_zh
                        else f"Set internal fold angle on {target_panel}:{line_id} to {angle:g} deg"
                    ),
                )
                panels_with_new_lines.add(target_panel)

        elif op_kind == "layer_clone":
            target_panel = resolve_panel_landmark(mop.get("target_landmark", "bodice_front"), panel_ids)
            direction = str(mop.get("direction", "under"))
            new_pid = f"{target_panel}_{'lining' if direction == 'under' else 'overlay'}"
            plan.add_step(
                {
                    "type": "layer_clone",
                    "panel_id": target_panel,
                    "direction": direction,
                    "new_panel_id": new_pid,
                    "sew_perimeter": bool(mop.get("sew_perimeter", True)),
                },
                stage=3,
                explanation=(
                    f"对 {target_panel} 执行层复制 ({direction}) 生成 {new_pid}"
                    if is_zh
                    else f"Layer-clone {target_panel} ({direction}) as {new_pid}"
                ),
            )
            if new_pid not in panel_ids:
                panel_ids.append(new_pid)
                edges_by_panel[new_pid] = list(edges_by_panel.get(target_panel, []))

    # ------------------------------------------------------------------
    # Stage 4: Sewing, Zippers & Surface Hardware Details
    # ------------------------------------------------------------------
    for mop in intent.md_ops:
        op_kind = str(mop.get("op", "")).lower()

        if op_kind == "auto_sew":
            plan.add_step(
                {
                    "type": "auto_sew",
                    "length_tol_pct": float(mop.get("length_tol_pct", 12.0)),
                    "replace_existing": bool(mop.get("replace_existing", False)),
                },
                stage=4,
                explanation=(
                    "执行自动缝合匹配并校验拼缝长度容差"
                    if is_zh
                    else "Run automatic sewing matcher and check seam length tolerance"
                ),
            )

        elif op_kind == "zipper":
            location = str(mop.get("location", "center_front"))
            open_ratio = float(mop.get("open_ratio", 0.0))
            if location in ("center_front", "center_back"):
                target_lm = "bodice_back" if location == "center_back" else mop.get("target_landmark", "bodice_front")
                # Check if already split into *_left and *_right with cut_edge
                existing_left = next((p for p in panel_ids if p.endswith("_left") and "cut_edge" in edges_by_panel.get(p, [])), None)
                existing_right = next((p for p in panel_ids if p.endswith("_right") and "cut_edge" in edges_by_panel.get(p, [])), None)
                if existing_left and existing_right:
                    pa, pb, ea, eb, rev = existing_left, existing_right, "cut_edge", "cut_edge", True
                else:
                    target_panel = resolve_panel_landmark(target_lm, panel_ids)
                    x_min, x_max, y_min, y_max = _panel_bbox(panels_by_id.get(target_panel))
                    cut_x = round(0.5 * (x_min + x_max), 5)
                    left_id, right_id = f"{target_panel}_left", f"{target_panel}_right"
                    plan.add_step(
                        {
                            "type": "edit_panel",
                            "panel_id": target_panel,
                            "op": "cut_and_sew",
                            "args": {
                                "cut_p0": [cut_x, round(y_min - 0.03, 5)],
                                "cut_p1": [cut_x, round(y_max + 0.03, 5)],
                                "new_id_a": left_id,
                                "new_id_b": right_id,
                                "sew": False,
                            },
                        },
                        stage=3,
                        explanation=(
                            f"沿中线切开 {target_panel} 为 {left_id} / {right_id} 以便安装拉链"
                            if is_zh
                            else f"Split {target_panel} along centerline into {left_id} / {right_id} for zipper placement"
                        ),
                    )
                    base_theta = 180.0 if location == "center_back" else 0.0
                    plan.add_step(
                        {
                            "type": "arrange_panel",
                            "panel_id": left_id,
                            "arrange": {"theta_deg": base_theta - 26.0},
                            "merge": True,
                        },
                        stage=4,
                        explanation=(
                            f"排布左侧门襟 {left_id} (theta={base_theta - 26.0:g}°)"
                            if is_zh
                            else f"Arrange left placket {left_id} at theta={base_theta - 26.0:g} deg"
                        ),
                    )
                    plan.add_step(
                        {
                            "type": "arrange_panel",
                            "panel_id": right_id,
                            "arrange": {"theta_deg": base_theta + 26.0},
                            "merge": True,
                        },
                        stage=4,
                        explanation=(
                            f"排布右侧门襟 {right_id} (theta={base_theta + 26.0:g}°)"
                            if is_zh
                            else f"Arrange right placket {right_id} at theta={base_theta + 26.0:g} deg"
                        ),
                    )
                    if target_panel in panel_ids:
                        panel_ids.remove(target_panel)
                    panel_ids.extend([left_id, right_id])
                    edges_by_panel[left_id] = ["cut_edge", "waist", "side_left", "armhole_left", "shoulder_left", "neckline"]
                    edges_by_panel[right_id] = ["cut_edge", "waist", "side_right", "armhole_right", "shoulder_right", "neckline"]
                    pa, pb, ea, eb, rev = left_id, right_id, "cut_edge", "cut_edge", True
            else:
                pa = resolve_panel_landmark("bodice_front", panel_ids)
                pb = resolve_panel_landmark("bodice_back", panel_ids)
                ea = resolve_edge_landmark("side_right", edges_by_panel.get(pa, []))
                eb = resolve_edge_landmark("side_right", edges_by_panel.get(pb, []))
                rev = False

            plan.add_step(
                {
                    "type": "manage_zipper",
                    "op": "add",
                    "panel_a": pa,
                    "edge_a": ea,
                    "panel_b": pb,
                    "edge_b": eb,
                    "open_ratio": open_ratio,
                    "reverse": rev,
                },
                stage=4,
                explanation=(
                    f"在 {pa}.{ea} 与 {pb}.{eb} 安装拉链 (拉开比例 {open_ratio * 100:.0f}%)"
                    if is_zh
                    else f"Attach zipper between {pa}.{ea} and {pb}.{eb} (open_ratio={open_ratio:.2f})"
                ),
            )

        elif op_kind == "seam_tape":
            target_panel = resolve_panel_landmark(mop.get("target_landmark", "bodice_front"), panel_ids)
            edge_name = resolve_edge_landmark(mop.get("edge_landmark", "shoulder"), edges_by_panel.get(target_panel, []))
            plan.add_step(
                {
                    "type": "manage_seam_tape",
                    "op": str(mop.get("action", "add")),
                    "panel_id": target_panel,
                    "edge_name": edge_name,
                    "stretch_scale": float(mop.get("stretch_scale", 0.98)),
                    "width_mm": float(mop.get("width_mm", 10.0)),
                },
                stage=4,
                explanation=(
                    f"在 {target_panel}.{edge_name} 添加防拉伸贴条 (宽 {mop.get('width_mm', 10.0):g}mm)"
                    if is_zh
                    else f"Add seam tape along {target_panel}.{edge_name} (width {mop.get('width_mm', 10.0):g}mm)"
                ),
            )

        elif op_kind == "topstitch":
            target_panel = resolve_panel_landmark(mop.get("target_landmark", "bodice_front"), panel_ids)
            edge_name = resolve_edge_landmark(mop.get("edge_landmark", "hem"), edges_by_panel.get(target_panel, []))
            rows = int(mop.get("rows", 1))
            plan.add_step(
                {
                    "type": "manage_topstitch",
                    "op": str(mop.get("action", "add")),
                    "panel_id": target_panel,
                    "edge_name": edge_name,
                    "rows": rows,
                    "offset_mm": float(mop.get("offset_mm", 3.0)),
                },
                stage=4,
                explanation=(
                    f"在 {target_panel}.{edge_name} 添加 {rows} 道明线"
                    if is_zh
                    else f"Add {rows}-row topstitch along {target_panel}.{edge_name}"
                ),
            )

        elif op_kind == "puckering":
            seam_id = str(planned_seams[0].get("id", "seam_0")) if planned_seams else "side_right_seam"
            plan.add_step(
                {
                    "type": "manage_puckering",
                    "op": str(mop.get("action", "add")),
                    "seam_id": seam_id,
                    "amplitude_mm": float(mop.get("amplitude_mm", 2.5)),
                    "wavelength_mm": float(mop.get("wavelength_mm", 18.0)),
                    "width_mm": float(mop.get("width_mm", 12.0)),
                },
                stage=4,
                explanation=(
                    f"为缝合线 {seam_id} 添加抽皱纹理效果"
                    if is_zh
                    else f"Add seam puckering effect on seam '{seam_id}'"
                ),
            )

    # ------------------------------------------------------------------
    # Stage 5: Fabric, MD Physics States, Pins/Tacks/Steam & Drape
    # ------------------------------------------------------------------
    for mop in intent.md_ops:
        op_kind = str(mop.get("op", "")).lower()

        if op_kind == "panel_sim_state":
            action = str(mop.get("action", "freeze"))
            raw_target = str(mop.get("target_landmark", "bodice_front"))
            target_ids: Any = "*" if raw_target == "*" else [resolve_panel_landmark(raw_target, panel_ids)]
            sim_cmd: dict[str, Any] = {
                "type": "set_panel_sim_state",
                "panel_ids": target_ids,
                "action": action,
            }
            for opt_k in ("strengthen_scale", "solidify_strength", "shrinkage_warp", "shrinkage_weft", "thickness_mm"):
                if opt_k in mop and mop[opt_k] is not None:
                    sim_cmd[opt_k] = float(mop[opt_k])
            plan.add_step(
                sim_cmd,
                stage=5,
                explanation=(
                    f"对 {target_ids} 执行 MD 物理状态操作: {action}"
                    if is_zh
                    else f"Apply MD panel simulation state '{action}' to {target_ids}"
                ),
            )

        elif op_kind == "pin":
            target_panel = resolve_panel_landmark(mop.get("target_landmark", "bodice_front"), panel_ids)
            pin_action = str(mop.get("action", "add"))
            pin_cmd: dict[str, Any] = {"type": "manage_pin", "op": pin_action}
            if pin_action == "add":
                pin_cmd["panel_id"] = target_panel
                pin_cmd["uv"] = list(mop.get("uv", [0.5, 0.85]))
                pin_cmd["group"] = str(mop.get("group", "default"))
            plan.add_step(
                pin_cmd,
                stage=5,
                explanation=(
                    f"在 {target_panel} 添加大头针固定 ({pin_cmd.get('group', 'default')})"
                    if is_zh
                    else f"Manage pin ({pin_action}) on {target_panel}"
                ),
            )

        elif op_kind == "tack":
            tack_action = str(mop.get("action", "add"))
            tack_cmd: dict[str, Any] = {"type": "manage_tack", "op": tack_action}
            if tack_action == "add":
                pa = resolve_panel_landmark(mop.get("target_landmark", "bodice_front"), panel_ids)
                kind = str(mop.get("kind", "panel_to_panel"))
                if kind == "panel_to_panel" and len(panel_ids) >= 2:
                    pb = resolve_panel_landmark("bodice_back", panel_ids)
                    if pb == pa:
                        pb = next((p for p in panel_ids if p != pa), pa)
                    tack_cmd.update(
                        {
                            "kind": "panel_to_panel",
                            "panel_a": pa,
                            "uv_a": [0.85, 0.5],
                            "panel_b": pb,
                            "uv_b": [0.85, 0.5],
                        }
                    )
                else:
                    tack_cmd.update(
                        {
                            "kind": "panel_to_avatar",
                            "panel_a": pa,
                            "uv_a": [0.5, 0.85],
                            "avatar_xyz": [0.0, 1.32, 0.12],
                        }
                    )
            plan.add_step(
                tack_cmd,
                stage=5,
                explanation=(
                    f"添加假缝固定 ({tack_cmd.get('kind', tack_action)})"
                    if is_zh
                    else f"Manage tack ({tack_action}, {tack_cmd.get('kind', 'clear')})"
                ),
            )

        elif op_kind == "steam_zone":
            target_panel = resolve_panel_landmark(mop.get("target_landmark", "bodice_front"), panel_ids)
            plan.add_step(
                {
                    "type": "manage_steam_zone",
                    "op": str(mop.get("action", "add")),
                    "panel_id": target_panel,
                    "center_uv": list(mop.get("center_uv", [0.5, 0.5])),
                    "radius_mm": float(mop.get("radius_mm", 60.0)),
                    "shrinkage": float(mop.get("shrinkage", 0.9)),
                },
                stage=5,
                explanation=(
                    f"在 {target_panel} 添加局部蒸汽收缩区 (shrinkage={mop.get('shrinkage', 0.9):.2f})"
                    if is_zh
                    else f"Add steam shrinkage zone on {target_panel} (shrinkage={mop.get('shrinkage', 0.9):.2f})"
                ),
            )

    if intent.fabric:
        plan.add_step(
            {
                "type": "assign_fabric",
                "panel_ids": "*",
                "fabric": intent.fabric,
            },
            stage=5,
            explanation=(
                f"将全部裁片面料切换为校准物理预设 '{intent.fabric}'"
                if is_zh
                else f"Assign calibrated fabric preset '{intent.fabric}' to all panels"
            ),
        )

    if intent.run_drape:
        plan.add_step(
            {
                "type": "simulate_drape",
                "steps": 8,
                "substeps": 4,
            },
            stage=5,
            explanation=(
                "执行 3D 物理垂坠试穿模拟并采集穿模/缝隙/应变指标"
                if is_zh
                else "Run 3D physics drape simulation and collect penetration/seam-gap/strain diagnostics"
            ),
        )

    # ------------------------------------------------------------------
    # Stage 6: Fit Inspection
    # ------------------------------------------------------------------
    if intent.run_diagnostics:
        plan.add_step(
            {
                "type": "inspect_diagnostics",
                "include_mesh_quality": True,
                "include_wearability": True,
            },
            stage=6,
            explanation=(
                "执行网格质量、人体可穿性及 3D 合体诊断检查"
                if is_zh
                else "Inspect mesh quality, wearability gate, and 3D fit diagnostics"
            ),
        )

    # ------------------------------------------------------------------
    # Stage 7: UV Packing, 3D Production Asset Export & Grading
    # ------------------------------------------------------------------
    if intent.pack_uvs:
        plan.add_step(
            {
                "type": "pack_uvs",
                "margin": 0.015,
            },
            stage=7,
            explanation=(
                "执行 0-1 UV 图集排布打包"
                if is_zh
                else "Pack all 2D pattern panels into normalized [0, 1] UV layout"
            ),
        )

    for asset_req in intent.export_3d_assets:
        afmt = str(asset_req.get("format", "usda"))
        acmd: dict[str, Any] = {"type": "export_3d_asset", "format": afmt}
        if output_dir:
            ext_map = {"usda": "garment.usda", "obj_thick": "garment_thick.obj", "obj_thin": "garment_thin.obj", "uv_svg": "uv_layout.svg"}
            acmd["output_path"] = f"{str(output_dir).rstrip('/')}/{ext_map.get(afmt, f'garment.{afmt}')}"
        plan.add_step(
            acmd,
            stage=7,
            explanation=(
                f"导出 3D 生产资产 ({afmt.upper()})"
                if is_zh
                else f"Export 3D production asset ({afmt})"
            ),
        )

    if intent.grade_sizes or intent.export_formats:
        sizes = list(intent.grade_sizes) if intent.grade_sizes else [resolved_size]
        formats = list(intent.export_formats) if intent.export_formats else ["dxf", "rul"]
        export_cmd: dict[str, Any] = {
            "type": "grade_and_export",
            "sizes": sizes,
            "formats": formats,
        }
        if output_dir:
            export_cmd["output_dir"] = str(output_dir)
        plan.add_step(
            export_cmd,
            stage=7,
            explanation=(
                f"执行多尺码放码 ({'/'.join(sizes)}) 并导出 {', '.join(f.upper() for f in formats)} 生产文件"
                if is_zh
                else f"Grade sizes ({', '.join(sizes)}) and export {', '.join(f.upper() for f in formats)} deliverables"
            ),
        )

    return plan


__all__ = [
    "STAGE_NAMES",
    "CompiledPlan",
    "compile_intent",
    "resolve_panel_landmark",
    "resolve_edge_landmark",
]

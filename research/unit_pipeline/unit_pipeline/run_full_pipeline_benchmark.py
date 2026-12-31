"""End-to-end 6-character benchmark for the Unit-Isolated Multi-Loop Character AI Pipeline.

Runs Unit 0 -> Unit 1 -> Unit 2 & Unit 3 -> Unit 4 on all 6 real 3D anime characters in
mrelay_research/data/anime3d_gt_dataset/, logs Search Loop + Check Loop + Active Repair metrics,
verifies layered OBJ export/reopen, and renders publication-grade PNG+SVG figures.
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Allow running directly as a script
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from unit_pipeline.geom_core import rasterize_parts
from unit_pipeline.unit0_decomposer import (
    PART_ACCESSORY,
    PART_BODY_SKIN,
    PART_CLOTH,
    PART_EYE,
    PART_FACE_SKIN,
    PART_HAIR,
    run_unit0_decomposer,
)
from unit_pipeline.unit1_body_loop import run_unit1_body_loop
from unit_pipeline.unit2_garment_loop import run_unit2_garment_loop
from unit_pipeline.unit3_hair_loop import run_unit3_hair_loop
from unit_pipeline.unit4_assembly_gate import run_unit4_assembly_gate


DATASET_DIR = ROOT / "data" / "anime3d_gt_dataset"
OUT_DATA_DIR = ROOT / "data"
OUT_ASSETS_DIR = ROOT / "assets"
OUT_MESH_DIR = OUT_ASSETS_DIR / "unit_pipeline_meshes"


def _colorize_u0_split(u0) -> np.ndarray:
    """Visualize Unit 0 PartGraph split: L0 face/body, L1 upper cloth, L2 lower cloth, Hair, Acc."""
    pm = u0.full_views["front_0deg"]["clean_partmask"]
    cm = u0.part_graph["cloth_masks"]
    H, W = pm.shape
    img = np.full((H, W, 3), 245, dtype=np.uint8)
    img[pm == PART_FACE_SKIN] = (250, 215, 190)
    img[pm == PART_EYE] = (40, 60, 140)
    img[pm == PART_BODY_SKIN] = (235, 195, 170)
    img[pm == PART_HAIR] = (140, 82, 185)
    img[pm == PART_ACCESSORY] = (230, 165, 50)
    if cm["has_cloth"]:
        img[cm["l1_front"]] = (65, 130, 215)
        img[cm["l2_front"]] = (40, 80, 145)
    # Draw waist split line + occluded boundary highlight in red
    occ = u0.full_views["front_0deg"]["boundaries"]["occluded_skin_boundary"]
    img[occ] = (225, 55, 55)
    return img


def _render_gallery_fig(results: List[Dict[str, Any]], out_png: Path, out_svg: Path) -> None:
    n_rows = len(results)
    cols = [
        "GT Front Reference",
        "Unit 0: PartGraph Split",
        "Unit 1: Frozen Bare L0",
        "Unit 4: Front NPR (0°)",
        "Unit 4: Oblique NPR (30°)",
        "Unit 4: Back NPR (180°)",
    ]
    fig, axes = plt.subplots(n_rows, 6, figsize=(15.5, 2.75 * n_rows), dpi=180)
    if n_rows == 1:
        axes = axes[None, :]
    plt.rcParams.update({"font.size": 8.5})

    for r, rec in enumerate(results):
        u0, u1, u4 = rec["u0"], rec["u1"], rec["u4"]
        cam_f = u0.full_views["front_0deg"]["camera"]
        cam_o = u0.full_views["oblique_30deg"]["camera"]
        cam_b = u0.full_views["back_180deg"]["camera"]

        imgs = [
            u0.full_views["front_0deg"]["rgb"],
            _colorize_u0_split(u0),
            rasterize_parts(u1.all_parts(), cam_f, render_rgb=True)["rgb"],
            rasterize_parts(u4.assembled_parts, cam_f, render_rgb=True)["rgb"],
            rasterize_parts(u4.assembled_parts, cam_o, render_rgb=True)["rgb"],
            rasterize_parts(u4.assembled_parts, cam_b, render_rgb=True)["rgb"],
        ]
        for c, im in enumerate(imgs):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CCCCCC")
                sp.set_linewidth(0.7)
            if r == 0:
                ax.set_title(cols[c], fontsize=9.5, fontweight="bold", pad=6)
            if c == 0:
                ax.set_ylabel(rec["row"]["character_id"], fontsize=8.5, fontweight="bold", rotation=90, labelpad=6)

    fig.suptitle("End-to-End 5-Unit Character Pipeline Gallery (n=6)", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.985])
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_svg)
    plt.close(fig)


def _render_checkloop_fig(rows: List[Dict[str, Any]], out_png: Path, out_svg: Path) -> None:
    chars = [r["character_id"].replace("_VRM1", "").replace("Anima_", "") for r in rows]
    x = np.arange(len(chars))
    w = 0.36

    fig, axes = plt.subplots(2, 2, figsize=(13.0, 8.6), dpi=180)
    plt.rcParams.update({"font.size": 9.0})

    # Panel A: Unit 2 Inter-Layer Triangle Intersections Before vs After Repair
    ax = axes[0, 0]
    b_ix = [r["u2_ix_before_total"] for r in rows]
    a_ix = [r["u2_ix_after_total"] for r in rows]
    ax.bar(x - w / 2, b_ix, w, label="Before Repair", color="#D95F5F")
    ax.bar(x + w / 2, a_ix, w, label="After Repair", color="#2E8B57")
    ax.set_ylabel("Intersecting Tri Pairs (count)")
    ax.set_title("A. Unit 2 Layer Intersection Repair")
    ax.set_xticks(x)
    ax.set_xticklabels(chars, rotation=20, ha="right")
    ax.set_ylim(0, max(max(b_ix), 5) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Panel B: Unit 2 OUT-2 312-Dir Skin-Mask Leak Repair
    ax = axes[0, 1]
    b_lk = [r["u2_312dir_leaked_before"] for r in rows]
    a_lk = [r["u2_312dir_leaked_after"] for r in rows]
    ax.bar(x - w / 2, b_lk, w, label="Initial Mask", color="#E08B3B")
    ax.bar(x + w / 2, a_lk, w, label="Post-Shrink Repair", color="#2E8B57")
    ax.set_ylabel("Leaked Boundary Samples (count / 312 dirs)")
    ax.set_title("B. Unit 2 OUT-2 312-Dir Mask Leak Repair")
    ax.set_xticks(x)
    ax.set_xticklabels(chars, rotation=20, ha="right")
    ax.set_ylim(0, max(max(b_lk), 5) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Panel C: Unit 3 HAIR-3 Multi-Elevation Exposed Scalp Pixels
    ax = axes[1, 0]
    b_sc = [r["u3_exposed_scalp_before_px"] for r in rows]
    a_sc = [r["u3_exposed_scalp_after_px"] for r in rows]
    ax.bar(x - w / 2, b_sc, w, label="Before Backing Repair", color="#8A56AC")
    ax.bar(x + w / 2, a_sc, w, label="After HAIR-3 Repair", color="#2E8B57")
    ax.set_ylabel("Exposed Protected Scalp (pixels, 18 views)")
    ax.set_title("C. Unit 3 HAIR-3 Scalp Exposure Repair")
    ax.set_xticks(x)
    ax.set_xticklabels(chars, rotation=20, ha="right")
    ax.set_ylim(0, max(max(b_sc), 10) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    # Panel D: Unit 3 @kensyouen_Y Outer Normal-Proxy Transfer Ablation
    ax = axes[1, 1]
    raw_j = [r["u3_raw_normal_jump_deg"] for r in rows]
    prx_j = [r["u3_proxy_normal_jump_deg"] for r in rows]
    ax.bar(x - w / 2, raw_j, w, label="Raw Geometric Normals", color="#6C7A89")
    ax.bar(x + w / 2, prx_j, w, label="Outer Normal-Proxy Transfer", color="#3A7CA5")
    ax.set_ylabel("Mean Adjacent Normal Jump (deg)")
    ax.set_title("D. Unit 3 Outer Normal-Proxy Smoothness Gain")
    ax.set_xticks(x)
    ax.set_xticklabels(chars, rotation=20, ha="right")
    ax.set_ylim(0, max(raw_j) * 1.25)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", frameon=True, fontsize=8.5)

    fig.suptitle("Multi-Unit Check-Loop Diagnostics & Repair Efficacy (n=6)", fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0.01, 0.01, 0.99, 0.965])
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_svg)
    plt.close(fig)


def _render_hair_closeup_fig(results: List[Dict[str, Any]], out_png: Path, out_svg: Path) -> None:
    """Render 6-character close-up Unit 3 stylized hair comparison (GT vs Reconstructed)."""
    n_rows = len(results)
    cols = [
        "GT Front", "Pred Front",
        "GT Left", "Pred Left",
        "GT Back", "Pred Back",
        "GT Oblique", "Pred Oblique",
        "GT Full Back", "Pred Full Back",
    ]
    fig, axes = plt.subplots(n_rows, 10, figsize=(21.5, 2.35 * n_rows), dpi=160)
    if n_rows == 1:
        axes = axes[None, :]
    plt.rcParams.update({"font.size": 8.0})

    for r, rec in enumerate(results):
        u0, u1, u3 = rec["u0"], rec["u1"], rec["u3"]
        row = rec["row"]
        parts_hair = u1.all_parts() + u3.hair_parts
        panels = []
        for vn in ("front_0deg", "left_90deg", "back_180deg", "oblique_30deg"):
            gt_v = u0.head_views[vn]
            pred_rgb = rasterize_parts(parts_hair, gt_v["camera"], render_rgb=True)["rgb"]
            panels.extend([gt_v["rgb"], pred_rgb])
        gt_fb = u0.full_views["back_180deg"]
        pred_fb = rasterize_parts(parts_hair, gt_fb["camera"], render_rgb=True)["rgb"]
        panels.extend([gt_fb["rgb"], pred_fb])

        for c, im in enumerate(panels):
            ax = axes[r, c]
            ax.imshow(im)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#CCCCCC")
                sp.set_linewidth(0.7)
            if r == 0:
                ax.set_title(cols[c], fontsize=8.8, fontweight="bold", pad=5)
            if c == 0:
                st = "PASS" if row["u3_passed"] else "FAIL"
                short_name = row["character_id"].replace("_VRM1", "")
                ax.set_ylabel(
                    f"{short_name}\n{row['u3_archetype']}\nIoU {row['u3_hair_5view_iou']:.2f}/{row['u3_hair_full_5view_iou']:.2f}\n[{st}]",
                    fontsize=7.5,
                    fontweight="bold",
                    color=("#1E7A44" if row["u3_passed"] else "#C0392B"),
                    labelpad=6,
                )

    fig.suptitle("Unit 3 Stylized Hair Reconstruction Audit (n=6)", fontsize=12, fontweight="bold", y=0.995)
    plt.tight_layout(rect=[0.005, 0.005, 0.995, 0.985])
    fig.savefig(out_png, dpi=160)
    fig.savefig(out_svg)
    plt.close(fig)


def main() -> None:
    OUT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    OUT_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MESH_DIR.mkdir(parents=True, exist_ok=True)

    char_dirs = sorted([p for p in DATASET_DIR.iterdir() if p.is_dir()])
    rows: List[Dict[str, Any]] = []
    full_audit: List[Dict[str, Any]] = []
    gallery_items: List[Dict[str, Any]] = []

    t_all = time.perf_counter()
    for cdir in char_dirs:
        t0 = time.perf_counter()
        u0 = run_unit0_decomposer(cdir)
        u1 = run_unit1_body_loop(u0)
        u2 = run_unit2_garment_loop(u0, u1)
        u3 = run_unit3_hair_loop(u0, u1)
        obj_path = OUT_MESH_DIR / f"{cdir.name}_layered.obj"
        u4 = run_unit4_assembly_gate(u0, u1, u2, u3, obj_path)
        elapsed_s = time.perf_counter() - t0

        u0_chk = u0.check_history[-1]
        u1_chk = u1.check_history[-1]
        u2_b, u2_a = u2.before_repair_metrics, u2.after_repair_metrics
        u3_b, u3_a = u3.before_repair_metrics, u3.after_repair_metrics
        u3_na = u3.normal_ablation

        u2_ix_b = int(u2_b.get("l1_vs_l0_intersections", 0) + u2_b.get("l2_vs_l0_intersections", 0) + u2_b.get("l2_vs_l1_intersections", 0))
        u2_ix_a = int(u2_a.get("l1_vs_l0_intersections", 0) + u2_a.get("l2_vs_l0_intersections", 0) + u2_a.get("l2_vs_l1_intersections", 0))

        row = {
            "character_id": cdir.name,
            "runtime_s": round(elapsed_s, 2),
            "all_units_passed": bool(u0.passed and u1.passed and u2.passed and u3.passed and u4.passed),
            # Unit 0
            "u0_passed": u0.passed,
            "u0_cov_iou": round(u0_chk["min_foreground_coverage_iou"], 4),
            "u0_l2_style": u0.part_graph["cloth_decomposition"]["l2_style"],
            "u0_bangs_clumps": u0.part_graph["hair_decomposition"]["n_bangs_clumps"],
            "u0_occ_skin_px": u0_chk["occluded_skin_boundary_px"],
            # Unit 1
            "u1_passed": u1.passed,
            "u1_search_iters": u1.search_iterations,
            "u1_repair_iters": u1.repair_iterations,
            "u1_neck_gap_mm": round(u1_chk["neck_seam_gap_mm"], 3),
            "u1_ear_gap_mm": round(u1_chk["ear_root_gap_mm"], 2),
            "u1_face_vis_iou": round(u1_chk["face_visible_iou"], 3),
            "u1_body_h_err_pct": round(u1.gt_audit["body_height_err_pct"], 2),
            "u1_head_w_err_pct": round(u1.gt_audit["head_width_err_pct"], 2),
            "u1_pose_ok": u1_chk["pose_probe_passed"],
            # Unit 2
            "u2_passed": u2.passed,
            "u2_repair_iters": u2.repair_iterations,
            "u2_ix_before_total": u2_ix_b,
            "u2_ix_after_total": u2_ix_a,
            "u2_l1_clr_after_mm": round(u2_a.get("l1_min_clearance_mm", 0.0), 2),
            "u2_l2_clr_after_mm": round(u2_a.get("l2_min_clearance_mm", 0.0), 2),
            "u2_312dir_leaked_before": int(u2_b.get("sweep312_leaked_samples", 0)),
            "u2_312dir_leaked_after": int(u2_a.get("sweep312_leaked_samples", 0)),
            "u2_cloth_front_iou": round(u2_a.get("cloth_front_iou", 0.0), 3),
            # Unit 3
            "u3_passed": u3.passed,
            "u3_archetype": str(u3_a.get("archetype", "unknown")),
            "u3_n_breakout_lobes": int(u3_a.get("n_breakout_lobes", 0)),
            "u3_repair_iters": u3.repair_iterations,
            "u3_exposed_scalp_before_px": int(u3_b["exposed_scalp_px"]),
            "u3_exposed_scalp_after_px": int(u3_a["exposed_scalp_px"]),
            "u3_head_ix_before": int(u3_b["hair_vs_face_intersections"] + u3_b["hair_vs_ear_intersections"]),
            "u3_head_ix_after": int(u3_a["hair_vs_face_intersections"] + u3_a["hair_vs_ear_intersections"]),
            "u3_body_ix_before": int(u3_b.get("hair_vs_body_intersections", 0)),
            "u3_body_ix_after": int(u3_a.get("hair_vs_body_intersections", 0)),
            "u3_hair_5view_iou": round(u3_a["mean_5view_hair_iou"], 3),
            "u3_hair_full_5view_iou": round(u3_a.get("mean_full_5view_hair_iou", 0.0), 3),
            "u3_max_blade_twist_deg": round(float(u3_a.get("max_blade_twist_deg", 0.0)), 1),
            "u3_raw_normal_jump_deg": round(u3_na["raw_mean_edge_normal_jump_deg"], 2),
            "u3_proxy_normal_jump_deg": round(u3_na["proxy_mean_edge_normal_jump_deg"], 2),
            "u3_normal_jump_red_pct": round(u3_na["normal_jump_reduction_pct"], 1),
            "u3_raw_outward_pct": round(u3_na["raw_outward_facing_pct"], 1),
            "u3_proxy_outward_pct": round(u3_na["proxy_outward_facing_pct"], 1),
            # Unit 4
            "u4_passed": u4.passed,
            "u4_hair_cloth_ix_before": u4.hair_vs_garment_before,
            "u4_hair_cloth_ix_after": u4.hair_vs_garment_after,
            "u4_full_5view_iou": round(u4.full_5view_silhouette_iou, 3),
            "u4_export_reopen_ok": u4.export_verify["passed"],
            "u4_total_tris": u4.total_triangles,
        }
        rows.append(row)
        full_audit.append({
            "summary": row,
            "u0_checks": u0.check_history,
            "u1_checks": u1.check_history,
            "u1_gt_audit": u1.gt_audit,
            "u2_checks": u2.check_history,
            "u3_before": u3_b,
            "u3_after": u3_a,
            "u3_normal_ablation": u3_na,
            "u4_export": u4.export_verify,
        })
        gallery_items.append({"row": row, "u0": u0, "u1": u1, "u3": u3, "u4": u4})

    total_s = time.perf_counter() - t_all

    # Write CSV & JSON
    csv_path = OUT_DATA_DIR / "unit_pipeline_6char_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    json_path = OUT_DATA_DIR / "unit_pipeline_6char_audit.json"
    json_path.write_text(json.dumps(full_audit, indent=2), encoding="utf-8")

    # Render figures
    fig1_png = OUT_ASSETS_DIR / "unit_pipeline_fig1_gallery.png"
    fig1_svg = OUT_ASSETS_DIR / "unit_pipeline_fig1_gallery.svg"
    fig2_png = OUT_ASSETS_DIR / "unit_pipeline_fig2_checkloops.png"
    fig2_svg = OUT_ASSETS_DIR / "unit_pipeline_fig2_checkloops.svg"
    fig3_png = OUT_ASSETS_DIR / "unit_pipeline_fig3_hair_closeup.png"
    fig3_svg = OUT_ASSETS_DIR / "unit_pipeline_fig3_hair_closeup.svg"
    _render_gallery_fig(gallery_items, fig1_png, fig1_svg)
    _render_checkloop_fig(rows, fig2_png, fig2_svg)
    _render_hair_closeup_fig(gallery_items, fig3_png, fig3_svg)

    # Print crisp verification summary
    print(f"=== END-TO-END 5-UNIT PIPELINE BENCHMARK COMPLETE ({total_s:.2f}s across n={len(rows)} chars) ===")
    import pandas as pd
    df = pd.DataFrame(rows)
    cols_main = [
        "character_id", "all_units_passed", "u3_archetype", "u3_n_breakout_lobes",
        "u3_exposed_scalp_before_px", "u3_exposed_scalp_after_px",
        "u3_head_ix_after", "u3_body_ix_after", "u3_hair_5view_iou", "u3_hair_full_5view_iou",
        "u3_max_blade_twist_deg", "u3_normal_jump_red_pct",
        "u4_hair_cloth_ix_before", "u4_hair_cloth_ix_after", "u4_full_5view_iou", "u4_export_reopen_ok",
    ]
    print(df[cols_main].to_markdown(index=False))
    print("\n--- AGGREGATE SUMMARY ---")
    print(f"Overall 5-Unit Gate Pass Rate: {df['all_units_passed'].sum()}/{len(df)}")
    print(f"Unit 1 Body Height Error (mean ± SD): {df['u1_body_h_err_pct'].mean():.2f}% ± {df['u1_body_h_err_pct'].std(ddof=1):.2f}%")
    print(f"Unit 1 Head Width Error  (mean ± SD): {df['u1_head_w_err_pct'].mean():.2f}% ± {df['u1_head_w_err_pct'].std(ddof=1):.2f}%")
    print(f"Unit 2 Layer Intersections: {df['u2_ix_before_total'].sum()} -> {df['u2_ix_after_total'].sum()} (after repair)")
    print(f"Unit 2 312-Dir Mask Leaks:  {df['u2_312dir_leaked_before'].sum()} -> {df['u2_312dir_leaked_after'].sum()} (after shrink repair)")
    print(f"Unit 3 Pass Rate: {df['u3_passed'].sum()}/{len(df)}")
    print(f"Unit 3 HAIR-3 Scalp Exposed px (108 cams): {df['u3_exposed_scalp_before_px'].sum()} -> {df['u3_exposed_scalp_after_px'].sum()} (after backing repair)")
    print(f"Unit 3 Hair-vs-Face/Ear Ix: {df['u3_head_ix_before'].sum()} -> {df['u3_head_ix_after'].sum()} (after repair)")
    print(f"Unit 3 Hair-vs-Body Ix:     {df['u3_body_ix_before'].sum()} -> {df['u3_body_ix_after'].sum()} (after repair)")
    print(f"Unit 3 5-View Head Hair IoU (mean ± SD): {df['u3_hair_5view_iou'].mean():.3f} ± {df['u3_hair_5view_iou'].std(ddof=1):.3f}")
    print(f"Unit 3 5-View Full Hair IoU (mean ± SD): {df['u3_hair_full_5view_iou'].mean():.3f} ± {df['u3_hair_full_5view_iou'].std(ddof=1):.3f}")
    print(f"Unit 3 Outer Normal-Proxy Jump Reduction (mean): {df['u3_normal_jump_red_pct'].mean():.1f}% "
          f"(outward-facing {df['u3_raw_outward_pct'].mean():.1f}% -> {df['u3_proxy_outward_pct'].mean():.1f}%)")
    print(f"Unit 4 Hair-vs-Garment Ix: {df['u4_hair_cloth_ix_before'].sum()} -> {df['u4_hair_cloth_ix_after'].sum()}")
    print(f"Unit 4 Full 5-View Silhouette IoU (mean ± SD): {df['u4_full_5view_iou'].mean():.3f} ± {df['u4_full_5view_iou'].std(ddof=1):.3f}")
    print(f"Unit 4 OBJ Export-Reopen Integrity: {df['u4_export_reopen_ok'].sum()}/{len(df)}")


if __name__ == "__main__":
    main()

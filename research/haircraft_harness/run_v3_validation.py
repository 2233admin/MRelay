#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""End-to-End 6-VRM Validation & Publication Figure Generator for HairCraft-Harness v3.

Runs the 100% Top-Down Semantic Authoring Baseline (`HeuristicBlueprintSearchPolicy`,
ZERO point-cloud strip-fitting, ZERO 3D GT leakage) across all 6 VRM benchmark characters:
  - Logs JSONL trajectories to `data/haircraft_v3_trajectories.jsonl`
  - Exports watertight OBJ meshes + native Blender 4.x/5.x Curve+Bevel+NormalProxy scripts
  - Runs strictly post-hoc offline 3D GT audit (`audit_against_gt_3d_offline`)
  - Saves `data/haircraft_v3_benchmark.{csv,json}`
  - Generates `assets/haircraft_v3_som_stages.{png,svg}` and `assets/haircraft_v3_vs_v25_gallery.{png,svg}`
"""

from __future__ import annotations

import ast
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path("/home/sandbox/workspace/mrelay_research")
sys.path.insert(0, str(ROOT))

from haircraft_harness.blender_compiler import compile_to_blender_py
from haircraft_harness.env import HairCraftEnv
from haircraft_harness.geometry_engine import CompiledClump, CompiledHairModel, compute_vertex_normals, export_compiled_obj
from haircraft_harness.schema import HairCraftProgram, SkullFrame
from haircraft_harness.som_renderer import (
    annotate_som_labels,
    rasterize_model_view,
    render_error_overlay,
)
from haircraft_harness.tasks import HeuristicBlueprintSearchPolicy, VRM_BENCHMARK_CHARS, load_vrm_benchmark_tasks
from haircraft_harness.verifier import audit_against_gt_3d_offline, audit_mesh_topology

from unit_pipeline.hair_rlvr_v2_pipeline import load_gt_hair_only_aligned


def _load_obj_mesh(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    verts: List[List[float]] = []
    faces: List[List[int]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("v "):
                parts = line.split()
                if len(parts) >= 4:
                    verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif line.startswith("f "):
                parts = line.split()[1:]
                idxs = [int(p.split("/")[0]) - 1 for p in parts]
                for k in range(1, len(idxs) - 1):
                    faces.append([idxs[0], idxs[k], idxs[k + 1]])
    return np.asarray(verts, dtype=np.float64), np.asarray(faces, dtype=np.int32)


def _rasterize_raw_mesh_cel(
    verts: np.ndarray,
    faces: np.ndarray,
    camera: Dict[str, Any],
    skull: SkullFrame,
    tint_rgb: Tuple[int, int, int] = (118, 134, 178),
    occlude_with_skull: bool = True,
) -> np.ndarray:
    """Render an external raw mesh (GT or v2.5) through the exact same orthographic cel rasterizer."""
    vn = compute_vertex_normals(verts, faces)
    dummy_prog = HairCraftProgram(character_id="raw", stage="done", skull=skull)
    part = CompiledClump(
        id="RawMesh",
        zone="back",
        layer_rank="mid",
        is_base_volume=False,
        is_wisp=False,
        vertices=verts,
        faces=faces,
        geom_normals=vn,
        custom_normals=vn,
    )
    model = CompiledHairModel(program=dummy_prog, parts=[part])
    ren = rasterize_model_view(model, camera, include_base=False, occlude_with_skull=occlude_with_skull)
    # Recolor with requested tint while keeping neutral mannequin head & ink outlines
    pid = ren["pid_map"]
    rgb = ren["cel_rgb"].copy()
    mask = pid >= 0
    if np.any(mask):
        fwd = np.asarray(camera["forward_vec"], dtype=np.float64)
        up = np.asarray(camera["up_vec"], dtype=np.float64)
        right = np.asarray(camera["right_vec"], dtype=np.float64)
        ld = -0.68 * fwd + 0.56 * up + 0.47 * right
        ld /= max(float(np.linalg.norm(ld)), 1e-9)
        ndotl = np.clip(np.sum(ren["normal_map"] * ld[None, None, :], axis=2), -1.0, 1.0)
        shade = np.where(ndotl > 0.28, 1.02, np.where(ndotl > -0.10, 0.78, 0.58))
        spec = np.where((ndotl > 0.84) & (ndotl < 0.94), 0.16, 0.0)
        base = np.asarray(tint_rgb, dtype=np.float32)
        lit = np.clip(base[None, None, :] * shade[:, :, None] + 255.0 * spec[:, :, None], 0, 255).astype(np.uint8)
        rgb[mask] = lit[mask]
        edge = np.zeros_like(mask)
        edge[:-1, :] |= pid[:-1, :] != pid[1:, :]
        edge[:, :-1] |= pid[:, :-1] != pid[:, 1:]
        rgb[edge & mask] = (34, 34, 42)
    return rgb


def main() -> None:
    t_global = time.time()
    out_data = ROOT / "data"
    out_assets = ROOT / "assets"
    out_meshes = out_assets / "haircraft_v3_meshes"
    out_examples = ROOT / "haircraft_harness" / "examples"
    out_meshes.mkdir(parents=True, exist_ok=True)
    out_examples.mkdir(parents=True, exist_ok=True)

    traj_path = out_data / "haircraft_v3_trajectories.jsonl"
    if traj_path.exists():
        traj_path.unlink()

    # Load v2.5 metrics for clean side-by-side reference
    v25_rows: Dict[str, Dict[str, str]] = {}
    with (out_data / "hair_ir_v25_ablation.csv").open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v25_rows[row["character_id"]] = row

    tasks = load_vrm_benchmark_tasks(view_set="head_views")
    rows: List[Dict[str, Any]] = []
    gallery_items: List[Dict[str, Any]] = []
    stage_snapshots_by_char: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for task in tasks:
        cid = task.character_id
        t0 = time.time()
        env = HairCraftEnv(
            max_steps=80,
            render_som_every_step=False,
            log_jsonl_path=traj_path,
        )
        pol = HeuristicBlueprintSearchPolicy()
        obs = env.reset(cid, task.skull, task.views_obs)
        pol.on_reset(obs, task.views_obs)

        snaps: Dict[str, Dict[str, Any]] = {}
        done = False
        while not done:
            act = pol.select_action(obs)
            obs, reward, done, info = env.step(act)
            stg = env.program.stage
            # Keep the latest snapshot for each visited stage
            if stg in ("macro", "primary", "detail", "done"):
                snaps[stg] = {
                    "program": env.program.clone(),
                    "compiled": env.compiled,
                    "diagnostic": obs["diagnostic"],
                    "step": env._step_idx,
                }

        stage_snapshots_by_char[cid] = snaps
        diag = obs["diagnostic"]
        m = diag["metrics"]
        pv_all, pf_all, _ = env.compiled.combined_mesh(include_base=True)
        topo = audit_mesh_topology(pv_all, pf_all)

        # Export watertight OBJ, IR JSON, and native editable Blender script
        obj_path = out_meshes / f"{cid}_v3.obj"
        export_compiled_obj(env.compiled, obj_path)
        (out_meshes / f"{cid}_v3_program.json").write_text(
            json.dumps(env.program.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        bl_path = out_examples / f"{cid}_v3_blender.py"
        bl_code = compile_to_blender_py(env.program, output_path=bl_path)
        ast.parse(bl_code)  # Verify valid Python syntax

        # Strictly post-hoc offline 3D GT audit (NEVER accessed inside HairCraftEnv!)
        V_gt, F_gt, _ = load_gt_hair_only_aligned(cid)
        gt3d = audit_against_gt_3d_offline(env.compiled, V_gt, F_gt, n_samples=8000)

        elapsed = time.time() - t0
        n_tris = int(sum(len(p.faces) for p in env.compiled.parts))
        n_verts = int(sum(len(p.vertices) for p in env.compiled.parts))
        gates_passed = int(sum(1 for v in diag["gates"].values() if v))
        gates_total = int(len(diag["gates"]))
        v25_r = v25_rows.get(cid, {})

        rec = {
            "character_id": cid,
            "archetype": env.program.blueprint.archetype,
            "final_stage": diag["stage"],
            "steps": int(env._step_idx),
            "all_gates_passed": int(diag["passed"]),
            "gates_passed_count": gates_passed,
            "gates_total": gates_total,
            "reward": float(diag["reward"]),
            "weighted_4v_iou": float(m["weighted_4v_iou"]),
            "front_iou": float(m["front_iou"]),
            "left_iou": float(m["left_iou"]),
            "right_iou": float(m["right_iou"]),
            "back_iou": float(m["back_iou"]),
            "dt_loss": float(m["dt_loss"]),
            "bangs_r": float(m["bangs_r"]),
            "bangs_mae_px": float(m["bangs_mae_px"]),
            "n_clumps": int(m["n_clumps"]),
            "n_wisps": int(m["n_wisps"]),
            "v25_n_cards": int(float(v25_r.get("v25_n_cards", 0))),
            "n_verts": n_verts,
            "n_tris": n_tris,
            "n_non_manifold": int(topo["n_non_manifold_edges"]),
            "n_degenerate": int(topo["n_degenerate"]),
            "skull_penetration_pct": float(m["skull_penetration_pct"]),
            "inter_clump_clash_pct": float(m["inter_clump_clash_pct"]),
            "median_primary_width_mm": float(m["median_primary_width_mm"]),
            "max_clump_area_pct": float(m["max_clump_area_pct"]),
            "base_volume_area_pct": float(m["base_volume_area_pct"]),
            "zigzag_rate": float(m["zigzag_rate"]),
            "binorm_twist_deg": float(m["binorm_twist_deg"]),
            "mean_edge_normal_jump_deg": float(m["mean_edge_normal_jump_deg"]),
            "normal_proxy_blend": float(m["normal_proxy_blend"]),
            "offline_world_cd_mm": float(gt3d["world_cd_mm"]),
            "offline_world_f10": float(gt3d["world_f10"]),
            "offline_world_nrm_deg": float(gt3d["world_nrm_deg"]),
            "blender_ast_ok": 1,
            "elapsed_s": round(elapsed, 2),
        }
        rows.append(rec)

        # Render tiles for GT vs v2.5 vs v3 comparison gallery (front_0deg)
        f_obs = task.views_obs["front_0deg"]
        cam_f = f_obs["camera"]
        ref_m = f_obs["hair_mask"]
        ref_rgb = f_obs["rgb"].copy()
        ref_rgb[~ref_m] = (ref_rgb[~ref_m].astype(np.float32) * 0.25 + 245.0 * 0.75).astype(np.uint8)

        gt_rgb = _rasterize_raw_mesh_cel(V_gt, F_gt, cam_f, task.skull, tint_rgb=(110, 128, 172), occlude_with_skull=True)
        v25_obj = out_assets / "hair_ir_v25_meshes" / f"{cid}_v25_smooth.obj"
        V_25, F_25 = _load_obj_mesh(v25_obj)
        v25_rgb = _rasterize_raw_mesh_cel(V_25, F_25, cam_f, task.skull, tint_rgb=(186, 134, 98), occlude_with_skull=True)

        v3_ren = rasterize_model_view(
            env.compiled,
            cam_f,
            include_base=True,
            occlude_with_skull=True,
            occluder_mask=f_obs["occluder_mask"],
        )
        v3_som = annotate_som_labels(v3_ren["cel_rgb"], v3_ren["pid_map"], v3_ren["part_names"], max_labels=10)
        v3_diff = render_error_overlay(v3_ren["visible_mask"], ref_m)

        gallery_items.append(
            {
                "rec": rec,
                "ref_rgb": ref_rgb,
                "gt_rgb": gt_rgb,
                "v25_rgb": v25_rgb,
                "v3_som": v3_som,
                "v3_diff": v3_diff,
            }
        )

        print(
            f"{cid:18s} | {rec['archetype']:14s} | stg={rec['final_stage']:6s} | "
            f"gates={gates_passed}/{gates_total} | R={rec['reward']:.3f} | "
            f"4vIoU={rec['weighted_4v_iou']:.3f} (F={rec['front_iou']:.3f},B={rec['back_iou']:.3f}) | "
            f"bangs_r={rec['bangs_r']:+.3f} (MAE={rec['bangs_mae_px']:.1f}px) | "
            f"cl={rec['n_clumps']:2d}+w={rec['n_wisps']} (v2.5={rec['v25_n_cards']}) | "
            f"pen={rec['skull_penetration_pct']:.2f}% | zz={rec['zigzag_rate']:.3f} | "
            f"CD={rec['offline_world_cd_mm']:.1f}mm F10={rec['offline_world_f10']:.3f} | {elapsed:.1f}s"
        )

    # Save CSV and JSON summaries
    csv_path = out_data / "haircraft_v3_benchmark.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    def _agg(key: str) -> Dict[str, float]:
        vals = [float(r[key]) for r in rows]
        return {"mean": round(float(np.mean(vals)), 4), "sd": round(float(np.std(vals, ddof=1)), 4), "min": round(float(np.min(vals)), 4), "max": round(float(np.max(vals)), 4)}

    summary = {
        "schema": "haircraft.v3.benchmark",
        "n_characters": len(rows),
        "n_reached_done": int(sum(1 for r in rows if r["final_stage"] == "done")),
        "n_all_gates_passed": int(sum(r["all_gates_passed"] for r in rows)),
        "aggregates": {
            k: _agg(k)
            for k in (
                "reward",
                "weighted_4v_iou",
                "front_iou",
                "left_iou",
                "right_iou",
                "back_iou",
                "dt_loss",
                "bangs_r",
                "bangs_mae_px",
                "n_clumps",
                "n_wisps",
                "v25_n_cards",
                "n_tris",
                "n_non_manifold",
                "skull_penetration_pct",
                "inter_clump_clash_pct",
                "median_primary_width_mm",
                "max_clump_area_pct",
                "base_volume_area_pct",
                "zigzag_rate",
                "binorm_twist_deg",
                "mean_edge_normal_jump_deg",
                "offline_world_cd_mm",
                "offline_world_f10",
                "offline_world_nrm_deg",
            )
        },
        "per_character": rows,
        "total_elapsed_s": round(time.time() - t_global, 2),
    }
    json_path = out_data / "haircraft_v3_benchmark.json"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # -----------------------------------------------------------------------
    # Figure 1: Stage 1 Macro -> Stage 2 Primary -> Stage 3 Detail/Done SoM Evolution
    # Pick best hero character that traversed all 3 stages (prefer Anima_SampleA/C/TwistSample_VRM1)
    # -----------------------------------------------------------------------
    hero_cid = None
    for cand in ("Anima_SampleA", "Anima_SampleC", "TwistSample_VRM1", "SeedSan_VRM1", "Sharp_Moonlight", "Anima_SampleB"):
        s_map = stage_snapshots_by_char.get(cand, {})
        if "macro" in s_map and ("primary" in s_map or "detail" in s_map) and ("done" in s_map or "detail" in s_map):
            hero_cid = cand
            break
    if hero_cid is None:
        hero_cid = rows[0]["character_id"]

    hero_task = [t for t in tasks if t.character_id == hero_cid][0]
    hero_snaps = stage_snapshots_by_char[hero_cid]
    stage_keys = [k for k in ("macro", "primary", "done") if k in hero_snaps]
    if len(stage_keys) < 3 and "detail" in hero_snaps and "done" not in stage_keys:
        stage_keys.append("detail")

    fig1, axes1 = plt.subplots(len(stage_keys), 5, figsize=(16.5, 3.35 * len(stage_keys)), dpi=180)
    if len(stage_keys) == 1:
        axes1 = axes1[None, :]
    col_titles_1 = ["2D Reference (Front)", "SoM Clumps (Front)", "SoM Clumps (Left 90°)", "SoM Clumps (Back 180°)", "Error Overlay (Front)"]
    for ci, ct in enumerate(col_titles_1):
        axes1[0, ci].set_title(ct, fontsize=10.5, fontweight="bold", pad=8)

    for ri, skey in enumerate(stage_keys):
        snap = hero_snaps[skey]
        mod = snap["compiled"]
        sd = snap["diagnostic"]
        sm = sd["metrics"]

        f_obs = hero_task.views_obs["front_0deg"]
        l_obs = hero_task.views_obs["left_90deg"]
        b_obs = hero_task.views_obs["back_180deg"]
        ref_f = f_obs["rgb"].copy()
        ref_f[~f_obs["hair_mask"]] = (ref_f[~f_obs["hair_mask"]].astype(np.float32) * 0.25 + 245.0 * 0.75).astype(np.uint8)

        rf = rasterize_model_view(mod, f_obs["camera"], True, True, f_obs["occluder_mask"])
        rl = rasterize_model_view(mod, l_obs["camera"], True, True, l_obs["occluder_mask"])
        rb = rasterize_model_view(mod, b_obs["camera"], True, True, b_obs["occluder_mask"])

        tiles = [
            ref_f,
            annotate_som_labels(rf["cel_rgb"], rf["pid_map"], rf["part_names"], max_labels=10),
            annotate_som_labels(rl["cel_rgb"], rl["pid_map"], rl["part_names"], max_labels=10),
            annotate_som_labels(rb["cel_rgb"], rb["pid_map"], rb["part_names"], max_labels=10),
            render_error_overlay(rf["visible_mask"], f_obs["hair_mask"]),
        ]
        for ci, img_t in enumerate(tiles):
            ax = axes1[ri, ci]
            ax.imshow(img_t, rasterized=True)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor("#d0d5dd")
                sp.set_linewidth(0.8)
        axes1[ri, 0].set_ylabel(
            f"Stage: {skey.upper()}\ncl={int(sm['n_clumps'])}+w={int(sm['n_wisps'])}\n4vIoU={sm['weighted_4v_iou']:.3f}\nR={sd['reward']:.3f}",
            fontsize=9.5,
            fontweight="bold",
            rotation=0,
            ha="right",
            va="center",
            labelpad=12,
        )

    fig1.suptitle(f"HairCraft-Harness v3 Stage-Gated SoM Evolution ({hero_cid})", fontsize=13, fontweight="bold", y=0.99)
    fig1.tight_layout(rect=[0.07, 0.0, 1.0, 0.96])
    fig1.savefig(out_assets / "haircraft_v3_som_stages.png", dpi=180, bbox_inches="tight")
    fig1.savefig(out_assets / "haircraft_v3_som_stages.svg", bbox_inches="tight")
    plt.close(fig1)

    # -----------------------------------------------------------------------
    # Figure 2: 6-VRM Gallery — 2D Target vs GT Hair vs v2.5 Strips vs v3 Clumps vs v3 Error
    # -----------------------------------------------------------------------
    fig2, axes2 = plt.subplots(len(gallery_items), 5, figsize=(16.5, 3.05 * len(gallery_items)), dpi=180)
    col_titles_2 = [
        "2D Target Reference",
        "GT Artist Hair (3D)",
        "v2.5 Point-Cloud Strips",
        "v3 Sculpted Clumps (SoM)",
        "v3 Diff (G=Hit R=Miss B=Over)",
    ]
    for ci, ct in enumerate(col_titles_2):
        axes2[0, ci].set_title(ct, fontsize=10.5, fontweight="bold", pad=8)

    for ri, item in enumerate(gallery_items):
        rec = item["rec"]
        imgs = [item["ref_rgb"], item["gt_rgb"], item["v25_rgb"], item["v3_som"], item["v3_diff"]]
        sublabels = [
            f"{rec['archetype']}",
            f"GT Mesh",
            f"v2.5: {rec['v25_n_cards']} strips",
            f"v3: {rec['n_clumps']} clumps+{rec['n_wisps']}w\npen={rec['skull_penetration_pct']:.1f}%",
            f"4vIoU={rec['weighted_4v_iou']:.3f} | F={rec['front_iou']:.3f}\nbangs r={rec['bangs_r']:+.2f}",
        ]
        for ci, (img_t, sl) in enumerate(zip(imgs, sublabels)):
            ax = axes2[ri, ci]
            ax.imshow(img_t, rasterized=True)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(sl, fontsize=8.5, labelpad=3)
            for sp in ax.spines.values():
                sp.set_edgecolor("#d0d5dd")
                sp.set_linewidth(0.8)
        axes2[ri, 0].set_ylabel(
            f"{rec['character_id']}\n[{rec['final_stage']}]",
            fontsize=9.5,
            fontweight="bold",
            rotation=0,
            ha="right",
            va="center",
            labelpad=10,
        )

    fig2.suptitle("GT Artist Hair vs v2.5 Point-Cloud Strips vs HairCraft-Harness v3", fontsize=13.5, fontweight="bold", y=0.995)
    fig2.tight_layout(rect=[0.08, 0.0, 1.0, 0.982])
    fig2.savefig(out_assets / "haircraft_v3_vs_v25_gallery.png", dpi=180, bbox_inches="tight")
    fig2.savefig(out_assets / "haircraft_v3_vs_v25_gallery.svg", bbox_inches="tight")
    plt.close(fig2)

    print("\n=== AGGREGATE SUMMARY (n=6, mean ± sd) ===")
    for k in (
        "weighted_4v_iou",
        "front_iou",
        "back_iou",
        "bangs_r",
        "bangs_mae_px",
        "n_clumps",
        "v25_n_cards",
        "n_non_manifold",
        "skull_penetration_pct",
        "inter_clump_clash_pct",
        "zigzag_rate",
        "binorm_twist_deg",
        "offline_world_cd_mm",
        "offline_world_f10",
    ):
        a = summary["aggregates"][k]
        print(f"  {k:24s}: {a['mean']:.4f} ± {a['sd']:.4f} (min={a['min']:.4f}, max={a['max']:.4f})")
    print(f"Reached done: {summary['n_reached_done']}/6 | All gates passed: {summary['n_all_gates_passed']}/6 | Total time: {summary['total_elapsed_s']}s")


if __name__ == "__main__":
    main()

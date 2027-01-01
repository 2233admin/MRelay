"""Synchronized 4-View 2D <-> 3D Set-of-Marks (SoM) diagnostic sheet renderer (.png + .svg)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection


def render_som_diagnostic_sheet(
    spec_v2: dict[str, Any],
    rust_result: dict[str, Any],
    output_png: str | Path,
    mode: str = "fit",
) -> dict[str, Any]:
    """Render synchronized 4-view diagnostic sheet: 2D Pattern SoM + 3D Front (+Z) + Back (-Z) + Side (+X)."""
    out_png = Path(output_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    out_svg = out_png.with_suffix(".svg")

    panel_meshes = rust_result["panel_meshes"]
    pos3d = np.asarray(rust_result["positions_3d"], dtype=np.float32)
    tris = np.asarray(rust_result["triangles"], dtype=np.int32)
    offsets = rust_result["panel_vertex_offsets"]
    diag = rust_result["diagnostics"]

    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.9), dpi=180)
    ax2d, ax_front, ax_back, ax_side = axes

    cmap = plt.get_cmap("tab10")
    panel_colors = {pm["panel_id"]: cmap(i % 10) for i, pm in enumerate(panel_meshes)}

    # --- View 1: 2D Pattern Layout with Set-of-Marks (SoM) badges ---
    cursor_x = 0.0
    cursor_y = 0.0
    row_h = 0.0
    max_row_w = 1.4
    for idx, pm in enumerate(panel_meshes):
        pid = pm["panel_id"]
        uv = np.asarray(pm["uv"], dtype=np.float32)
        ptris = np.asarray(pm["triangles"], dtype=np.int32)
        min_xy = uv.min(axis=0)
        max_xy = uv.max(axis=0)
        w, h = float(max_xy[0] - min_xy[0]), float(max_xy[1] - min_xy[1])
        if cursor_x + w > max_row_w and cursor_x > 0.0:
            cursor_x = 0.0
            cursor_y -= row_h + 0.14
            row_h = 0.0
        shift = np.array([cursor_x - min_xy[0], cursor_y - min_xy[1]], dtype=np.float32)
        uv_s = uv + shift
        poly_verts = uv_s[ptris]
        pc = PolyCollection(
            poly_verts,
            facecolors=[(*panel_colors[pid][:3], 0.35)],
            edgecolors=[(*panel_colors[pid][:3], 0.55)],
            linewidths=0.35,
            rasterized=True,
        )
        ax2d.add_collection(pc)
        cx = float(uv_s[:, 0].mean())
        cy = float(uv_s[:, 1].mean())
        ax2d.text(
            cx,
            cy,
            f"P{idx}\nL{pm['layer']}",
            ha="center",
            va="center",
            fontsize=7.0,
            fontweight="bold",
            color="white",
            bbox={"boxstyle": "round,pad=0.2", "fc": "#1f2937", "ec": panel_colors[pid], "lw": 1.0},
        )
        cursor_x += w + 0.12
        row_h = max(row_h, h)

    ax2d.autoscale()
    ax2d.set_aspect("equal", adjustable="datalim")
    ax2d.set_xlabel("Pattern X (m)")
    ax2d.set_ylabel("Pattern Y (m)")
    ax2d.set_title("2D Pattern Layout (SoM)", fontsize=9.5, fontweight="bold")
    ax2d.grid(True, linestyle=":", alpha=0.35)

    # --- Per-triangle strain proxy for fit/strain/stress modes ---
    uv_all = np.zeros((pos3d.shape[0], 2), dtype=np.float32)
    tri_panel_color = np.zeros((tris.shape[0], 4), dtype=np.float32)
    vert_panel_idx = np.zeros((pos3d.shape[0],), dtype=np.int32)
    for idx, pm in enumerate(panel_meshes):
        off = int(offsets[pm["panel_id"]])
        p_uv = np.asarray(pm["uv"], dtype=np.float32)
        uv_all[off : off + p_uv.shape[0]] = p_uv
        vert_panel_idx[off : off + p_uv.shape[0]] = idx

    e3d = np.linalg.norm(pos3d[tris[:, 1]] - pos3d[tris[:, 0]], axis=1)
    e2d = np.maximum(np.linalg.norm(uv_all[tris[:, 1]] - uv_all[tris[:, 0]], axis=1), 1e-5)
    strain_pct = np.clip((e3d / e2d - 1.0) * 100.0, -15.0, 25.0)
    norm_s = (strain_pct + 15.0) / 40.0
    fit_cmap = plt.get_cmap("RdYlBu_r")

    for ti in range(tris.shape[0]):
        if mode in ("fit", "strain", "stress"):
            tri_panel_color[ti] = fit_cmap(float(norm_s[ti]))
        else:
            pidx = int(vert_panel_idx[tris[ti, 0]])
            tri_panel_color[ti] = cmap(pidx % 10)

    def render_3d_view(
        ax: Any,
        proj_xy: np.ndarray,
        depth_v: np.ndarray,
        xlabel: str,
        title: str,
        visible_thresh: float = -0.02,
    ) -> None:
        tri_depth = depth_v[tris].mean(axis=1)
        order = np.argsort(tri_depth)
        polys = proj_xy[tris[order]]
        colors = tri_panel_color[order]
        pc = PolyCollection(
            polys,
            facecolors=colors,
            edgecolors=(0.12, 0.12, 0.12, 0.18),
            linewidths=0.25,
            rasterized=True,
        )
        ax.add_collection(pc)
        placed: list[tuple[float, float]] = []
        for idx, pm in enumerate(panel_meshes):
            off = int(offsets[pm["panel_id"]])
            cnt = len(pm["uv"])
            if float(depth_v[off : off + cnt].mean()) >= visible_thresh:
                bx = float(proj_xy[off : off + cnt, 0].mean())
                by = float(proj_xy[off : off + cnt, 1].mean())
                for _ in range(10):
                    if all(abs(bx - px) > 0.068 or abs(by - py) > 0.068 for px, py in placed):
                        break
                    by += 0.072
                placed.append((bx, by))
                ax.text(
                    bx,
                    by,
                    f"P{idx}",
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    fontweight="bold",
                    color="white",
                    bbox={"boxstyle": "circle,pad=0.18", "fc": "#111827", "ec": "white", "lw": 0.8},
                )
        ax.autoscale()
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Height Y (m)")
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.35)

    # View 2: 3D Front (+Z)
    render_3d_view(
        ax_front,
        np.stack([pos3d[:, 0], pos3d[:, 1]], axis=1),
        pos3d[:, 2],
        "X (m)",
        "3D Drape Front (+Z)",
    )
    # View 3: 3D Back (-Z)
    render_3d_view(
        ax_back,
        np.stack([-pos3d[:, 0], pos3d[:, 1]], axis=1),
        -pos3d[:, 2],
        "-X (m)",
        "3D Drape Back (-Z)",
    )
    # View 4: 3D Side (+X)
    render_3d_view(
        ax_side,
        np.stack([-pos3d[:, 2], pos3d[:, 1]], axis=1),
        pos3d[:, 0],
        "-Z (m)",
        "3D Drape Side (+X)",
        visible_thresh=-0.05,
    )

    if mode in ("fit", "strain", "stress"):
        sm = plt.cm.ScalarMappable(cmap=fit_cmap, norm=plt.Normalize(vmin=-15.0, vmax=25.0))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax_side, fraction=0.05, pad=0.04)
        cbar.set_label("Edge Strain (%)", fontsize=8.5)

    title_name = str(spec_v2.get("name", "garment")).replace("_", " ").title()
    fig.suptitle(
        f"4-View 2D-3D SoM {mode.upper()}: {title_name}"[:58],
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.93])
    fig.savefig(out_png, dpi=180)
    fig.savefig(out_svg)
    plt.close(fig)

    return {
        "png": str(out_png),
        "svg": str(out_svg),
        "views": ["2d_pattern", "3d_front", "3d_back", "3d_side"],
        "mode": mode,
        "panel_legend": ", ".join(f"P{i}={pm['panel_id']}" for i, pm in enumerate(panel_meshes)),
        "max_strain_pct": f"{diag['max_strain_pct']:.2f}",
    }

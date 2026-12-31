# SPDX-License-Identifier: GPL-3.0-or-later
"""Multi-View Set-of-Marks (SoM) Clump Renderer & Diagnostic Error-Overlay Engine.

Pure NumPy + PIL/Matplotlib orthographic Z-buffer renderer producing:
  - Per-clump cel-shaded renders with crisp silhouette & clump-boundary outlines
  - Set-of-Marks (SoM) named-clump annotations (`Bangs_C1`, `Side_L1`, `Back_M2`)
  - Pixel-level Red/Blue/Green/Yellow error overlays (Red=missing, Blue=overshoot,
    Green=matched, Yellow=skull-penetration warning pixels)
  - 4-view composite panels ready for both human inspection and VLM multimodal input.
"""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .geometry_engine import CompiledClump, CompiledHairModel


# High-contrast artist-friendly distinct clump color palette (RGB 0..255)
CLUMP_PALETTE: List[Tuple[int, int, int]] = [
    (91, 143, 249),   # cornflower blue
    (90, 216, 166),   # mint green
    (246, 189, 22),   # warm amber
    (232, 104, 74),   # coral red
    (109, 200, 236),  # sky cyan
    (146, 112, 202),  # soft violet
    (255, 157, 77),   # tangerine
    (38, 154, 153),   # teal
    (255, 153, 195),  # sakura pink
    (160, 201, 86),   # lime
    (184, 134, 11),   # ochre
    (114, 137, 218),  # periwinkle
    (217, 95, 140),   # magenta rose
    (77, 175, 124),   # jade
    (230, 140, 105),  # peach
    (128, 177, 211),  # powder blue
]

ZONE_BASE_TINT: Dict[str, Tuple[int, int, int]] = {
    "base": (95, 102, 118),
    "bangs": (235, 125, 92),
    "side_L": (92, 178, 226),
    "side_R": (108, 205, 160),
    "back": (152, 128, 212),
    "crown": (232, 188, 78),
    "tail_L": (222, 116, 178),
    "tail_R": (244, 154, 96),
    "tail_C": (188, 138, 216),
    "ahoge": (245, 210, 74),
    "wisp": (122, 222, 210),
}


def project_points_ortho(pts: np.ndarray, camera: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project 3D world points (N, 3) into orthographic pixel coordinates (px, py, depth_m)."""
    c = np.asarray(camera["center_xyz_m"], dtype=np.float64)
    r_vec = np.asarray(camera["right_vec"], dtype=np.float64)
    u_vec = np.asarray(camera["up_vec"], dtype=np.float64)
    f_vec = np.asarray(camera["forward_vec"], dtype=np.float64)
    ppm = float(camera["px_per_m"])
    W = float(camera["width_px"])
    H = float(camera["height_px"])

    rel = pts - c[None, :]
    x_cam = rel @ r_vec
    y_cam = rel @ u_vec
    z_cam = rel @ f_vec
    px = 0.5 * W + x_cam * ppm
    py = 0.5 * H - y_cam * ppm
    return px, py, z_cam


def _rasterize_skull_ellipsoid(
    skull_center: np.ndarray,
    skull_radii: np.ndarray,
    camera: Dict[str, Any],
    scale: float = 0.985,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Analytical ray-ellipsoid intersection for orthographic Z-buffer occlusion (zero 3D GT)."""
    W = int(camera["width_px"])
    H = int(camera["height_px"])
    c_cam = np.asarray(camera["center_xyz_m"], dtype=np.float64)
    r_vec = np.asarray(camera["right_vec"], dtype=np.float64)
    u_vec = np.asarray(camera["up_vec"], dtype=np.float64)
    f_vec = np.asarray(camera["forward_vec"], dtype=np.float64)
    ppm = float(camera["px_per_m"])

    xs = (np.arange(W, dtype=np.float64) + 0.5 - 0.5 * W) / ppm
    ys = (0.5 * H - (np.arange(H, dtype=np.float64) + 0.5)) / ppm
    gx, gy = np.meshgrid(xs, ys)  # (H, W)

    # Ray origin O(x,y) = c_cam + gx*r_vec + gy*u_vec; ray direction D = f_vec
    O = c_cam[None, None, :] + gx[:, :, None] * r_vec[None, None, :] + gy[:, :, None] * u_vec[None, None, :]
    rad = np.maximum(skull_radii * float(scale), 1e-4)
    a = (O - skull_center[None, None, :]) / rad[None, None, :]
    b = f_vec / rad

    A = float(np.dot(b, b))
    B = 2.0 * np.sum(a * b[None, None, :], axis=2)
    C = np.sum(a * a, axis=2) - 1.0
    disc = B * B - 4.0 * A * C
    hit = disc >= 0.0

    z_skull = np.full((H, W), np.inf, dtype=np.float64)
    n_skull = np.zeros((H, W, 3), dtype=np.float32)
    if np.any(hit):
        t_front = (-B[hit] - np.sqrt(np.maximum(disc[hit], 0.0))) / (2.0 * A)
        z_skull[hit] = t_front
        P_hit = O[hit] + t_front[:, None] * f_vec[None, :]
        n_hit = (P_hit - skull_center[None, :]) / (rad[None, :] ** 2)
        n_hit /= np.maximum(np.linalg.norm(n_hit, axis=1, keepdims=True), 1e-9)
        n_skull[hit] = n_hit.astype(np.float32)
    return hit, z_skull, n_skull


def rasterize_model_view(
    model: CompiledHairModel,
    camera: Dict[str, Any],
    include_base: bool = True,
    occlude_with_skull: bool = True,
    occluder_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Vectorized exact per-pixel Z-buffer rasterizer returning mask, depth, clump_id_map, normals, cel RGB."""
    W = int(camera["width_px"])
    H = int(camera["height_px"])
    fwd = np.asarray(camera["forward_vec"], dtype=np.float64)
    up = np.asarray(camera["up_vec"], dtype=np.float64)
    right = np.asarray(camera["right_vec"], dtype=np.float64)

    z_flat = np.full(H * W, np.inf, dtype=np.float64)
    pid_flat = np.full(H * W, -1, dtype=np.int32)
    n_flat = np.zeros((H * W, 3), dtype=np.float32)

    skull_c = np.asarray(model.program.skull.center_m, dtype=np.float64)
    skull_r = np.asarray(model.program.skull.radii_m, dtype=np.float64)
    if occlude_with_skull:
        s_hit, s_z, s_n = _rasterize_skull_ellipsoid(skull_c, skull_r, camera, scale=0.985)
        s_hit_f = s_hit.reshape(-1)
        z_flat[s_hit_f] = s_z.reshape(-1)[s_hit_f]
        pid_flat[s_hit_f] = -2  # canonical skull mannequin head
        n_flat[s_hit_f] = s_n.reshape(-1, 3)[s_hit_f]

    part_names: List[str] = []
    part_colors: List[Tuple[int, int, int]] = []
    max_chunk_pix = 160_000

    clump_counter = 0
    for p_idx, part in enumerate(model.parts):
        if part.is_base_volume and not include_base:
            part_names.append(part.id)
            part_colors.append(ZONE_BASE_TINT["base"])
            continue
        part_names.append(part.id)
        if part.is_base_volume:
            col = ZONE_BASE_TINT["base"]
        else:
            col = CLUMP_PALETTE[clump_counter % len(CLUMP_PALETTE)]
            clump_counter += 1
        part_colors.append(col)

        if len(part.faces) == 0 or len(part.vertices) == 0:
            continue

        V = part.vertices
        F = part.faces
        px, py, pz = project_points_ortho(V, camera)
        v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        areas = 0.5 * np.linalg.norm(fn, axis=1)
        fn_u = fn / np.maximum(2.0 * areas[:, None], 1e-12)
        vn = part.custom_normals

        x0, x1, x2 = px[F[:, 0]], px[F[:, 1]], px[F[:, 2]]
        y0, y1, y2 = py[F[:, 0]], py[F[:, 1]], py[F[:, 2]]
        z0, z1, z2 = pz[F[:, 0]], pz[F[:, 1]], pz[F[:, 2]]
        area_2d = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)

        f_sign = np.where((fn_u @ fwd) <= 0.0, 1.0, -1.0)
        n0_all = vn[F[:, 0]] * f_sign[:, None]
        n1_all = vn[F[:, 1]] * f_sign[:, None]
        n2_all = vn[F[:, 2]] * f_sign[:, None]

        min_x = np.maximum(0, np.floor(np.minimum(np.minimum(x0, x1), x2)).astype(np.int32))
        max_x = np.minimum(W - 1, np.ceil(np.maximum(np.maximum(x0, x1), x2)).astype(np.int32))
        min_y = np.maximum(0, np.floor(np.minimum(np.minimum(y0, y1), y2)).astype(np.int32))
        max_y = np.minimum(H - 1, np.ceil(np.maximum(np.maximum(y0, y1), y2)).astype(np.int32))

        valid = (
            np.isfinite(area_2d)
            & (np.abs(area_2d) > 1e-4)
            & (areas > 1e-12)
            & (min_x <= max_x)
            & (min_y <= max_y)
        )
        v_idx = np.where(valid)[0]
        if len(v_idx) == 0:
            continue

        bw_all = max_x[v_idx] - min_x[v_idx] + 1
        bh_all = max_y[v_idx] - min_y[v_idx] + 1
        npix_all = bw_all * bh_all

        n_v = len(v_idx)
        pos = 0
        while pos < n_v:
            acc = 0
            end = pos
            while end < n_v and (end == pos or acc + int(npix_all[end]) <= max_chunk_pix):
                acc += int(npix_all[end])
                end += 1

            fi_b = v_idx[pos:end]
            bw_b = bw_all[pos:end]
            npix_b = npix_all[pos:end]
            min_x_b = min_x[fi_b]
            min_y_b = min_y[fi_b]
            pos = end

            total_p = int(np.sum(npix_b))
            if total_p == 0:
                continue

            tri_rep = np.repeat(np.arange(len(fi_b), dtype=np.int32), npix_b)
            starts = np.cumsum(npix_b) - npix_b
            local = np.arange(total_p, dtype=np.int32) - np.repeat(starts, npix_b)
            bw_rep = bw_b[tri_rep]
            gx = min_x_b[tri_rep] + (local % bw_rep)
            gy = min_y_b[tri_rep] + (local // bw_rep)

            g_fi = fi_b[tri_rep]
            px_c = gx.astype(np.float64) + 0.5
            py_c = gy.astype(np.float64) + 0.5

            ax, ay = x0[g_fi], y0[g_fi]
            bx, by = x1[g_fi], y1[g_fi]
            cx, cy = x2[g_fi], y2[g_fi]
            inv_a = 1.0 / area_2d[g_fi]

            w0 = ((bx - px_c) * (cy - py_c) - (cx - px_c) * (by - py_c)) * inv_a
            w1 = ((cx - px_c) * (ay - py_c) - (ax - px_c) * (cy - py_c)) * inv_a
            w2 = 1.0 - w0 - w1

            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            g_fi = g_fi[inside]
            gx = gx[inside]
            gy = gy[inside]
            w0 = w0[inside]
            w1 = w1[inside]
            w2 = w2[inside]

            z_val = w0 * z0[g_fi] + w1 * z1[g_fi] + w2 * z2[g_fi]
            flat_idx = gy * W + gx

            # Sort front-to-back per pixel so closest wins cleanly
            order = np.lexsort((z_val, flat_idx))
            flat_s = flat_idx[order]
            keep = np.empty(len(flat_s), dtype=bool)
            keep[0] = True
            keep[1:] = flat_s[1:] != flat_s[:-1]

            best_idx = order[keep]
            f_u = flat_idx[best_idx]
            z_u = z_val[best_idx]
            better = z_u < z_flat[f_u]
            if not np.any(better):
                continue

            upd_f = f_u[better]
            upd_b = best_idx[better]
            z_flat[upd_f] = z_u[better]
            pid_flat[upd_f] = p_idx
            nn = (
                w0[upd_b, None] * n0_all[g_fi[upd_b]]
                + w1[upd_b, None] * n1_all[g_fi[upd_b]]
                + w2[upd_b, None] * n2_all[g_fi[upd_b]]
            )
            nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
            n_flat[upd_f] = nn.astype(np.float32)

    z_map = z_flat.reshape(H, W)
    pid_map = pid_flat.reshape(H, W)
    n_map = n_flat.reshape(H, W, 3)
    mask = pid_map >= 0

    # Visible mask excluding back hair strictly behind 2D body/neck occluder (if provided)
    visible_mask = mask.copy()
    if occluder_mask is not None:
        occ = np.asarray(occluder_mask, dtype=bool)
        _, _, skull_z_arr = project_points_ortho(skull_c[None, :], camera)
        skull_z_mid = float(skull_z_arr[0])
        # Exclude hair behind the skull midline that is occluded by foreground 2D body/neck
        hidden_behind_body = occ & (z_map > skull_z_mid - 0.010)
        visible_mask = mask & (~hidden_behind_body)

    # Cel-shaded per-clump render + neutral mannequin head + crisp anime ink contour lines
    rgb = np.full((H, W, 3), 248, dtype=np.uint8)
    light_dir = -0.68 * fwd + 0.56 * up + 0.47 * right
    light_dir /= max(float(np.linalg.norm(light_dir)), 1e-9)
    ndotl = np.clip(np.sum(n_map * light_dir[None, None, :], axis=2), -1.0, 1.0)
    shade = np.where(ndotl > 0.28, 1.02, np.where(ndotl > -0.10, 0.78, 0.58))
    spec = np.where((ndotl > 0.84) & (ndotl < 0.94), 0.16, 0.0)

    # Render neutral alabaster mannequin head first (pid == -2)
    skull_vis = pid_map == -2
    if np.any(skull_vis):
        s_shade = np.where(ndotl > 0.15, 0.98, 0.86)
        base_skin = np.array([235.0, 226.0, 220.0], dtype=np.float32)
        rgb[skull_vis] = np.clip(base_skin[None, :] * s_shade[skull_vis, None], 0, 255).astype(np.uint8)

    if np.any(mask):
        col_lut = np.asarray(part_colors, dtype=np.float32)
        base_c = col_lut[np.clip(pid_map, 0, len(col_lut) - 1)]
        lit = np.clip(base_c * shade[:, :, None] + 255.0 * spec[:, :, None], 0, 255).astype(np.uint8)
        rgb[mask] = lit[mask]

    # Crisp dark outlines on clump-ID boundaries and silhouette edges
    edge = np.zeros((H, W), dtype=bool)
    edge[:-1, :] |= pid_map[:-1, :] != pid_map[1:, :]
    edge[:, :-1] |= pid_map[:, :-1] != pid_map[:, 1:]
    rgb[edge & mask] = (34, 34, 42)
    rgb[edge & skull_vis] = (145, 138, 134)

    return {
        "mask": mask,
        "visible_mask": visible_mask,
        "depth_m": z_map,
        "pid_map": pid_map,
        "normal_map": n_map,
        "cel_rgb": rgb,
        "part_names": part_names,
        "part_colors": part_colors,
    }


def annotate_som_labels(
    cel_rgb: np.ndarray,
    pid_map: np.ndarray,
    part_names: Sequence[str],
    max_labels: int = 18,
    min_pixels: int = 45,
) -> np.ndarray:
    """Overlay crisp Set-of-Marks (SoM) named-clump labels onto the rendered image."""
    img = Image.fromarray(cel_rgb.copy())
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    H, W = pid_map.shape

    candidates: List[Tuple[int, int, str, float, float]] = []
    for p_idx, name in enumerate(part_names):
        if name.startswith("__"):
            continue
        ys, xs = np.where(pid_map == p_idx)
        n_px = len(ys)
        if n_px < min_pixels:
            continue
        cy = float(np.median(ys))
        cx = float(np.median(xs))
        # Snap anchor to nearest in-mask pixel if median fell outside concave lock
        if pid_map[int(round(cy)), int(round(cx))] != p_idx:
            d2 = (ys - cy) ** 2 + (xs - cx) ** 2
            k_best = int(np.argmin(d2))
            cy, cx = float(ys[k_best]), float(xs[k_best])
        candidates.append((n_px, p_idx, name, cx, cy))

    # Label largest/most prominent visible clumps first while avoiding label-box overlap
    candidates.sort(key=lambda t: t[0], reverse=True)
    placed_boxes: List[Tuple[int, int, int, int]] = []
    drawn = 0
    for n_px, p_idx, name, cx, cy in candidates:
        if drawn >= max_labels:
            break
        short = name if len(name) <= 10 else name[:10]
        tw = len(short) * 6 + 4
        th = 11
        x0 = max(2, min(W - tw - 2, int(round(cx - tw * 0.5))))
        y0 = max(2, min(H - th - 2, int(round(cy - th * 0.5))))
        x1, y1 = x0 + tw, y0 + th
        # Simple overlap check
        overlap = False
        for bx0, by0, bx1, by1 in placed_boxes:
            if not (x1 + 2 < bx0 or x0 > bx1 + 2 or y1 + 2 < by0 or y0 > by1 + 2):
                overlap = True
                break
        if overlap:
            continue
        placed_boxes.append((x0, y0, x1, y1))
        draw.rectangle([x0, y0, x1, y1], fill=(20, 22, 30), outline=(255, 255, 255))
        draw.text((x0 + 2, y0 + 1), short, fill=(255, 255, 255), font=font)
        drawn += 1

    return np.asarray(img, dtype=np.uint8)


def render_error_overlay(
    pred_mask: np.ndarray,
    ref_mask: np.ndarray,
    penetration_px: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build pixel-level diagnostic overlay: Green=match, Red=missing, Blue=overshoot, Yellow=collision."""
    H, W = ref_mask.shape
    out = np.full((H, W, 3), 246, dtype=np.uint8)
    both = pred_mask & ref_mask
    miss = ref_mask & (~pred_mask)
    over = pred_mask & (~ref_mask)

    out[both] = (92, 196, 132)   # green = matched silhouette
    out[miss] = (232, 74, 74)    # red = under-covered / missing hair
    out[over] = (72, 132, 232)   # blue = over-covered / protruding hair
    if penetration_px is not None and np.any(penetration_px):
        out[penetration_px] = (250, 212, 38)  # yellow = skull penetration alert
    return out


def render_som_diagnostic_panel(
    model: CompiledHairModel,
    views_obs: Dict[str, Dict[str, Any]],
    view_order: Sequence[str] = ("front_0deg", "left_90deg", "right_270deg", "back_180deg"),
    save_path: Optional[Path] = None,
    title: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, Dict[str, Any]]]:
    """Render 3-row x N-view diagnostic panel: Row 0=Ref Mask/RGB, Row 1=SoM Labeled Cel, Row 2=Error Diff.

    Returns (panel_rgb_uint8, per_view_renders_dict).
    """
    per_view: Dict[str, Dict[str, Any]] = {}
    tiles_ref: List[np.ndarray] = []
    tiles_som: List[np.ndarray] = []
    tiles_diff: List[np.ndarray] = []

    active_views = [v for v in view_order if v in views_obs]
    for vname in active_views:
        vobs = views_obs[vname]
        cam = vobs["camera"]
        ref_m = np.asarray(vobs["hair_mask"], dtype=bool)
        ren = rasterize_model_view(
            model,
            cam,
            include_base=True,
            occlude_with_skull=bool(vobs.get("occlude_with_skull", True)),
            occluder_mask=vobs.get("occluder_mask"),
        )
        som = annotate_som_labels(ren["cel_rgb"], ren["pid_map"], ren["part_names"])
        diff = render_error_overlay(ren["visible_mask"], ref_m)
        ren["som_rgb"] = som
        ren["diff_rgb"] = diff
        per_view[vname] = ren

        if "rgb" in vobs and vobs["rgb"] is not None:
            ref_tile = np.asarray(vobs["rgb"], dtype=np.uint8).copy()
            # Dim background outside hair mask so reference silhouette is unmistakable
            bg = ~ref_m
            ref_tile[bg] = (ref_tile[bg].astype(np.float32) * 0.25 + 245.0 * 0.75).astype(np.uint8)
        else:
            ref_tile = np.full((*ref_m.shape, 3), 246, dtype=np.uint8)
            ref_tile[ref_m] = (55, 65, 85)

        tiles_ref.append(ref_tile)
        tiles_som.append(som)
        tiles_diff.append(diff)

    if not tiles_som:
        empty = np.full((64, 64, 3), 246, dtype=np.uint8)
        return empty, per_view

    # Normalize tile height for clean grid stacking
    tile_h = tiles_som[0].shape[0]
    tile_w = tiles_som[0].shape[1]
    pad = 6
    hdr_h = 26
    n_cols = len(active_views)
    grid_w = n_cols * tile_w + (n_cols + 1) * pad
    grid_h = hdr_h + 3 * tile_h + 4 * pad
    canvas = np.full((grid_h, grid_w, 3), 252, dtype=np.uint8)

    for col, vname in enumerate(active_views):
        x0 = pad + col * (tile_w + pad)
        for row_i, arr in enumerate((tiles_ref[col], tiles_som[col], tiles_diff[col])):
            if arr.shape[0] != tile_h or arr.shape[1] != tile_w:
                arr = np.asarray(Image.fromarray(arr).resize((tile_w, tile_h), Image.NEAREST))
            y0 = hdr_h + pad + row_i * (tile_h + pad)
            canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = arr

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()
    banner = title or f"{model.program.character_id} | stage={model.program.stage} | clumps={len(model.clump_parts())} | Red=Miss Blue=Over"
    draw.text((8, 6), banner, fill=(25, 28, 36), font=font)

    out_arr = np.asarray(img, dtype=np.uint8)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        img.save(save_path)
    return out_arr, per_view


def encode_rgb_to_png_b64(rgb: np.ndarray) -> str:
    """Encode an RGB uint8 numpy image to base64 PNG string for OpenAI-compatible VLM APIs."""
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")

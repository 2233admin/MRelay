# SPDX-License-Identifier: GPL-3.0-or-later
"""Finding eyes, nose and mouth on an anime face, and the 13 key frames of its shadow.

From Anime Face SDF Baker 1.2.0 by Timeless0720, https://github.com/Timeless0720/Anime-Face-SDF-Baker
Changed for MRelay in December 2026: only these functions are kept; they no longer read bpy, points on the
eyes and in the mouth come in as arrays in the space of the face; `edge` flattens the border on brow and cheek; the nose
shadow is a wedge at the bridge, its light spot goes out sooner, the triangle under the eye shrinks later.
"""

import json
from collections import defaultdict, deque

import numpy as np

from . import sdf_engine


def _detect_overlapping_mirror_uv(face, uvs):
    """检测原生 UV 是否存在会导致烘焙污染的自重叠：
    1. 全脸或局部（如独立嘴唇岛）左右半脸跨中轴镜像折叠重叠在同一块 UV 区域；
    2. 背面/眼窝内腔/面具内壁/口腔内衬等背向面直接叠压在前脸皮肤 UV 上。"""
    pts = face.projected.reshape(-1, 3)
    uv_flat = uvs.reshape(-1, 2)
    front = pts[:, 2] > -0.02
    left_m = front & (pts[:, 0] < 0.44) & (pts[:, 1] > 0.12) & (pts[:, 1] < 0.78)
    right_m = front & (pts[:, 0] > 0.56) & (pts[:, 1] > 0.12) & (pts[:, 1] < 0.78)
    if int(left_m.sum()) >= 30 and int(right_m.sum()) >= 30:
        uv_l = uv_flat[left_m].mean(axis=0)
        uv_r = uv_flat[right_m].mean(axis=0)
        if float(np.hypot(uv_l[0] - uv_r[0], uv_l[1] - uv_r[1])) < 0.035:
            return True

    # 像素网格级碰撞检测
    tri_c = face.projected.mean(axis=1)  # (N, 3)
    tri_uv = uvs.mean(axis=1)            # (N, 2)
    f_tri = (tri_c[:, 2] > -0.02) & (tri_c[:, 1] > 0.06) & (tri_c[:, 1] < 0.88)
    if int(f_tri.sum()) < 40:
        return False
    G = 128
    gu = np.clip((tri_uv[:, 0] * G).astype(np.int32), 0, G - 1)
    gv = np.clip((tri_uv[:, 1] * G).astype(np.int32), 0, G - 1)
    cell_id = gv * G + gu

    # 1) 跨中轴左右镜像碰撞（抓出局部岛左右重叠）
    l_mask = f_tri & (tri_c[:, 0] < 0.465)
    r_mask = f_tri & (tri_c[:, 0] > 0.535)
    if int(l_mask.sum()) >= 10 and int(r_mask.sum()) >= 10:
        l_cells = set(cell_id[l_mask].tolist())
        r_cells = set(cell_id[r_mask].tolist())
        collide = l_cells & r_cells
        if len(collide) >= 4:
            l_hits = sum(1 for c in cell_id[l_mask].tolist() if c in collide)
            r_hits = sum(1 for c in cell_id[r_mask].tolist() if c in collide)
            if l_hits >= 8 and r_hits >= 8:
                return True

    # 2) 前脸可见核心 vs 背面/内腔三角形 UV 叠压污染检测
    e1 = face.projected[:, 1] - face.projected[:, 0]
    e2 = face.projected[:, 2] - face.projected[:, 0]
    nrm = np.cross(e1, e2)
    nlen = np.linalg.norm(nrm, axis=1)
    valid_n = nlen > 1e-10
    nz_unit = np.zeros(len(tri_c), dtype=np.float64)
    nz_unit[valid_n] = nrm[valid_n, 2] / nlen[valid_n]
    # 用最靠前 25% 脸部核心面的法线符号自动校准朝前方向，不依赖绕序约定
    core_front = f_tri & valid_n & (tri_c[:, 0] > 0.25) & (tri_c[:, 0] < 0.75)
    if int(core_front.sum()) >= 20:
        z_hi = float(np.quantile(tri_c[core_front, 2], 0.75))
        front_sign = 1.0 if float(np.median(nz_unit[core_front & (tri_c[:, 2] >= z_hi)])) >= 0.0 else -1.0
        facing_z = nz_unit * front_sign
        front_vis = (
            (facing_z > 0.25) & valid_n
            & (tri_c[:, 1] > 0.08) & (tri_c[:, 1] < 0.88)
            & (tri_c[:, 0] > 0.12) & (tri_c[:, 0] < 0.88)
        )
        back_tri = (facing_z < -0.20) & valid_n
        if int(front_vis.sum()) >= 30 and int(back_tri.sum()) >= 8:
            fv_cells = set(cell_id[front_vis].tolist())
            bk_cells = set(cell_id[back_tri].tolist())
            fb_col = fv_cells & bk_cells
            if len(fb_col) >= 6:
                bk_hits = sum(1 for c in cell_id[back_tri].tolist() if c in fb_col)
                if bk_hits >= 8:
                    return True
    return False


def _detect_eye_bounds(face, ny, z_nose, eyes=None):
    """二级物理真值眼眶定位引擎：
    1级（最高精度）：从 face.triangles 原始拓扑开放边界边提取左右眼洞（对称融合防偏斜），
                    精准拿到真实下眼眶底线 eye_bot_y 及外/内眼角 [eye_x_out, eye_x_in]；
    2级（精准兜底）：无缝闭眼网格则按 face.alignment 精确投影同物体的眼白/瞳孔材质槽；
    3级（比例兜底）：按鼻尖高度推算标准眼位。
    """
    tris = face.triangles
    proj = face.projected
    pts = proj.reshape(-1, 3)
    n_verts = int(tris.max()) + 1 if len(tris) else 0
    v_proj = np.zeros((n_verts, 3), dtype=np.float64)
    if n_verts > 0:
        v_proj[tris.ravel()] = pts

    # MRelay：眼睛的点由调用方给出（脸的空间），不再按材质名去找
    pupil_bot_guard = None
    pupil_mid_guard = None
    if eyes is not None and len(eyes):
        lp = eyes[(eyes[:, 0] > 0.12) & (eyes[:, 0] < 0.46) & (eyes[:, 1] > ny) & (eyes[:, 1] < 0.78)]
        if len(lp) >= 6:
            pupil_bot_guard = float(np.percentile(lp[:, 1], 5))
            pupil_mid_guard = float(np.percentile(lp[:, 1], 50))
    # === 1级：左右眼洞拓扑开放边界连通环（免疫眉毛/双眼皮/上眼影扁环高密度干扰！） ===
    if len(tris) > 0:
        all_e = np.vstack((
            np.sort(tris[:, [0, 1]], axis=1),
            np.sort(tris[:, [1, 2]], axis=1),
            np.sort(tris[:, [2, 0]], axis=1),
        ))
        uniq_e, cnts = np.unique(all_e, axis=0, return_counts=True)
        b_edges = uniq_e[cnts == 1]
        if len(b_edges) > 0:
            y_floor = max(ny + 0.012, (pupil_bot_guard - 0.065) if pupil_bot_guard is not None else 0.0)
            # 1a. 先按拓扑连通分量拆分独立边界环，精准识别饱满对称的左右真实眼洞环（过滤扁平眉毛/双眼皮/外轮廓环）
            adj = defaultdict(list)
            for u, v in b_edges:
                iu, iv = int(u), int(v)
                adj[iu].append(iv)
                adj[iv].append(iu)
            vis_v = set()
            left_loops, right_loops = [], []
            for sv in adj.keys():
                if sv in vis_v:
                    continue
                q = deque([sv])
                vis_v.add(sv)
                comp = []
                while q:
                    cur = q.popleft()
                    comp.append(cur)
                    for nb in adj[cur]:
                        if nb not in vis_v:
                            vis_v.add(nb)
                            q.append(nb)
                if len(comp) < 8:
                    continue
                cp = v_proj[comp]
                x0, x1 = float(cp[:, 0].min()), float(cp[:, 0].max())
                y0, y1 = float(cp[:, 1].min()), float(cp[:, 1].max())
                zm = float(np.median(cp[:, 2]))
                lw, lh = x1 - x0, y1 - y0
                # 排除整脸大外轮廓环、耳洞(背面z太深)、扁平眉毛/双眼皮缝(lh<0.045且高宽比<0.24)
                if lw < 0.07 or lw > 0.36 or lh < 0.045 or lh > 0.30:
                    continue
                if (lh / max(lw, 1e-5)) < 0.24:
                    continue
                if zm < z_nose - 0.22:
                    continue
                if y0 < y_floor or y1 > 0.78:
                    continue
                cx = 0.5 * (x0 + x1)
                cy = 0.5 * (y0 + y1)
                item = {"pts": cp[:, :2], "x0": x0, "x1": x1, "y0": y0, "y1": y1, "cx": cx, "cy": cy, "w": lw, "h": lh, "n": len(comp)}
                if 0.13 <= cx <= 0.44 and x1 < 0.485:
                    left_loops.append(item)
                elif 0.56 <= cx <= 0.87 and x0 > 0.515:
                    right_loops.append(item)

            # 优先匹配左右高度/宽度/镜像位置对称且最饱满的真实眼洞环对（选高度大且更靠近鼻尖上方的眼洞，远离高处眉毛！）
            best_loop_pts = None
            best_pair_sc = -1e9
            for ll in left_loops:
                for rl in right_loops:
                    sym_x = abs((ll["cx"] + rl["cx"]) - 1.0)
                    sym_y = abs(ll["cy"] - rl["cy"])
                    sym_h = abs(ll["h"] - rl["h"])
                    if sym_x > 0.06 or sym_y > 0.05 or sym_h > 0.05:
                        continue
                    avg_h = 0.5 * (ll["h"] + rl["h"])
                    avg_y0 = 0.5 * (ll["y0"] + rl["y0"])
                    # 饱满高度优先，且明显偏向位于下方的真实眼洞而非上方眉毛/眼皮折痕
                    sc = avg_h * 8.0 - max(0.0, avg_y0 - (ny + 0.08)) * 3.0 - (sym_x + sym_y) * 4.0
                    if sc > best_pair_sc:
                        best_pair_sc = sc
                        rm = rl["pts"].copy()
                        rm[:, 0] = 1.0 - rm[:, 0]
                        best_loop_pts = np.vstack((ll["pts"], rm))

            if best_loop_pts is not None and len(best_loop_pts) >= 12:
                eye_x_out = float(np.percentile(best_loop_pts[:, 0], 4))
                eye_x_in = float(np.percentile(best_loop_pts[:, 0], 96))
                eye_bot_y = float(np.percentile(best_loop_pts[:, 1], 4))
                eye_top_y = float(np.percentile(best_loop_pts[:, 1], 96))
                if pupil_bot_guard is not None:
                    hi_guard = (
                        pupil_bot_guard + max(0.012, 0.55 * max(0.0, pupil_mid_guard - pupil_bot_guard))
                        if pupil_mid_guard is not None else pupil_bot_guard + 0.018
                    )
                    eye_bot_y = float(np.clip(eye_bot_y, pupil_bot_guard - 0.006, hi_guard))
                if (eye_x_in - eye_x_out) >= 0.08 and (eye_top_y - eye_bot_y) >= 0.03:
                    return {
                        "eye_x_out": eye_x_out,
                        "eye_x_in": eye_x_in,
                        "eye_bot_y": eye_bot_y,
                        "eye_top_y": eye_top_y,
                        "src": f"eye_loop({len(best_loop_pts)}v)",
                    }

            # 1b. 若眼洞未独立成环（如拆缝半开眼眶），退回原密度峰聚类
            mids = 0.5 * (v_proj[b_edges[:, 0]] + v_proj[b_edges[:, 1]])
            eye_l = mids[
                (mids[:, 0] > 0.135) & (mids[:, 0] < 0.445)
                & (mids[:, 1] > y_floor) & (mids[:, 1] < 0.76)
                & (mids[:, 2] > z_nose - 0.22)
            ]
            eye_r = mids[
                (mids[:, 0] > 0.555) & (mids[:, 0] < 0.865)
                & (mids[:, 1] > y_floor) & (mids[:, 1] < 0.76)
                & (mids[:, 2] > z_nose - 0.22)
            ]
            # 合并左右眼（右眼 X 镜像为 1 - x）
            comb = []
            if len(eye_l) >= 6:
                comb.append(eye_l[:, :2])
            if len(eye_r) >= 6:
                er_m = eye_r[:, :2].copy()
                er_m[:, 0] = 1.0 - er_m[:, 0]
                comb.append(er_m)
            if comb:
                c_pts = np.vstack(comb)
                # 密度峰聚类剔除可能混入的发际线/眉毛碎边（在 Y 上锁定最密集的眼洞主簇）
                ys = c_pts[:, 1]
                best_y, best_n = float(np.median(ys)), -1
                for yp in ys:
                    n_w = int((np.abs(ys - yp) <= 0.085).sum())
                    if n_w > best_n:
                        best_n = n_w
                        best_y = float(np.median(ys[np.abs(ys - yp) <= 0.085]))
                cl = c_pts[np.abs(ys - best_y) <= 0.11]
                if len(cl) >= 6:
                    eye_x_out = float(np.percentile(cl[:, 0], 6))
                    eye_x_in = float(np.percentile(cl[:, 0], 94))
                    eye_bot_y = float(np.percentile(cl[:, 1], 5))
                    # 双向瞳孔护栏：
                    # - 下界（pupil_bot - 0.006）：防止脸颊拆缝/孔洞拉低掉到颧骨；
                    # - 上界（pupil_bot + 0.55*(pupil_mid - pupil_bot)）：既放行「下眼皮遮住超大埋藏眼球」类模型的真实眼洞，
                    #   又能挡住把上眼眶/眼腰当成下眼眶导致倒三角冲进眼珠的异常高边！
                    if pupil_bot_guard is not None:
                        hi_guard = (
                            pupil_bot_guard + max(0.012, 0.55 * max(0.0, pupil_mid_guard - pupil_bot_guard))
                            if pupil_mid_guard is not None else pupil_bot_guard + 0.018
                        )
                        eye_bot_y = float(np.clip(eye_bot_y, pupil_bot_guard - 0.006, hi_guard))
                    eye_top_y = float(np.percentile(cl[:, 1], 95))
                    if (eye_x_in - eye_x_out) >= 0.08 and (eye_top_y - eye_bot_y) >= 0.03:
                        return {
                            "eye_x_out": eye_x_out,
                            "eye_x_in": eye_x_in,
                            "eye_bot_y": eye_bot_y,
                            "eye_top_y": eye_top_y,
                            "src": f"eye_topo({len(cl)}e)",
                        }

    # === 2级：调用方给出的眼睛 ===
    if eyes is not None and len(eyes):
        lp = eyes[(eyes[:, 0] > 0.12) & (eyes[:, 0] < 0.46) & (eyes[:, 1] > ny + 0.01) & (eyes[:, 1] < 0.78)]
        if len(lp) >= 6:
            return {
                "eye_x_out": float(np.percentile(lp[:, 0], 8)),
                "eye_x_in": float(np.percentile(lp[:, 0], 92)),
                "eye_bot_y": float(np.percentile(lp[:, 1], 8)),
                "eye_top_y": float(np.percentile(lp[:, 1], 92)),
                "src": "eyes",
            }
    # === 3级：标准兜底 ===
    return {
        "eye_x_out": 0.175,
        "eye_x_in": 0.375,
        "eye_bot_y": float(np.clip(ny + 0.062, 0.31, 0.46)),
        "eye_top_y": float(np.clip(ny + 0.185, 0.43, 0.60)),
        "src": "eye_fallback",
    }


def _detect_mouth_and_lip_y(face, ny, z_nose, chin_y, mouth=None):
    """三级物理真值嘴缝定位引擎：
    1级（最高精度）：从 face.triangles 原始拓扑索引中直接提取前向脸内部开放边界边（嘴缝/嘴洞环），
                    即使闭嘴上下唇坐标完全重合也能 100% 识别裂口；
    2级（精准兜底）：若脸部网格完全无缝闭合，则精确投影同物体上的真实口腔/唇/牙/舌材质槽前缘顶点；
    3级（曲线兜底）：纯闭合无口腔槽模型退回中轴深度凹槽（视为嘴缝本身）或下庭比例；
    最终统一由真实嘴缝下沿 mouth_bottom_y 向下偏移清晰的下嘴唇厚度，数学保证阴影绝不贴嘴线或跑到嘴上方。
    """
    tris = face.triangles  # (N_tris, 3) 原始拓扑重映射顶点索引
    proj = face.projected  # (N_tris, 3, 3)
    pts = proj.reshape(-1, 3)

    # 重建每个拓扑顶点的精确投影坐标 (V, 3)
    n_verts = int(tris.max()) + 1 if len(tris) else 0
    v_proj = np.zeros((n_verts, 3), dtype=np.float64)
    if n_verts > 0:
        v_proj[tris.ravel()] = pts

    mouth_y = None
    mouth_bottom_y = None
    mouth_width = None
    source_tag = "fallback"

    # === 1级：拓扑开放边界边（嘴缝/嘴洞环） ===
    if len(tris) > 0:
        e01 = np.sort(tris[:, [0, 1]], axis=1)
        e12 = np.sort(tris[:, [1, 2]], axis=1)
        e20 = np.sort(tris[:, [2, 0]], axis=1)
        all_e = np.vstack((e01, e12, e20))
        uniq_e, cnts = np.unique(all_e, axis=0, return_counts=True)
        b_edges = uniq_e[cnts == 1]
        if len(b_edges) > 0:
            mids = 0.5 * (v_proj[b_edges[:, 0]] + v_proj[b_edges[:, 1]])
            # 筛选中轴前向脸内部嘴缝（排除左右眼洞、脸外缘及后脑勺/脖子背面）
            m_mask = (
                (np.abs(mids[:, 0] - 0.5) < 0.068)
                & (mids[:, 1] > max(0.04, chin_y + 0.015))
                & (mids[:, 1] < ny - 0.042)
                & (mids[:, 2] > z_nose - 0.14)
            )
            cand = mids[m_mask]
            # 进一步确认这些边界边确实跨越中轴 |x-0.5| < 0.035（避免抓到内眼角单边碎边）
            if len(cand) >= 4 and int((np.abs(cand[:, 0] - 0.5) < 0.035).sum()) >= 2:
                # 若上下出现多簇（例如下巴-脖子材质拆缝边界边也落入搜索框），
                # 通过 1D 密度峰值锁定最密集的主嘴缝簇（排除下巴接缝/鼻孔等离群边界边）！
                in_mouth_band = cand[(cand[:, 1] >= ny - 0.19) & (cand[:, 1] <= ny - 0.052)]
                if len(in_mouth_band) >= 4:
                    cand = in_mouth_band
                ys_c = cand[:, 1]
                # 找每个候选 y 周围 ±0.012 窗内边数最多的密度峰（平局优先更靠近中轴的簇）
                best_peak_y = float(np.median(ys_c))
                best_cnt = -1
                for y_probe in ys_c:
                    in_win = cand[np.abs(ys_c - y_probe) <= 0.012]
                    c_win = len(in_win)
                    if c_win > best_cnt and int((np.abs(in_win[:, 0] - 0.5) < 0.035).sum()) >= 2:
                        best_cnt = c_win
                        best_peak_y = float(np.median(in_win[:, 1]))
                cluster = cand[np.abs(ys_c - best_peak_y) <= 0.015]
                if len(cluster) >= 4:
                    mouth_y = float(np.median(cluster[:, 1]))
                    mouth_bottom_y = max(mouth_y - 0.012, float(np.percentile(cluster[:, 1], 15)))
                    mouth_width = float(np.percentile(cluster[:, 0], 95) - np.percentile(cluster[:, 0], 5))
                    source_tag = f"topo_boundary({len(cluster)}/{len(cand)}e)"

    # === 2级：调用方给出的口腔、牙齿 ===
    if mouth_y is None and mouth is not None and len(mouth) >= 6:
        front_p = mouth[mouth[:, 2] >= np.percentile(mouth[:, 2], 75)]
        px_med = float(np.median(front_p[:, 0]))
        py_med = float(np.median(front_p[:, 1]))
        if abs(px_med - 0.5) <= 0.085 and max(0.04, ny - 0.21) <= py_med <= ny - 0.052:
            mouth_y = py_med
            mouth_bottom_y = min(py_med, max(py_med - 0.008, float(np.percentile(front_p[:, 1], 25))))
            source_tag = "mouth"
    # === 3级：中轴 3D 凹槽（视为嘴缝本身！）+ 比例兜底 ===
    if mouth_y is None:
        c_line = pts[(np.abs(pts[:, 0] - 0.5) < 0.028) & (pts[:, 2] > z_nose - 0.14)]
        bins_y, bins_z = [], []
        step_y = 0.008
        y_cur = max(chin_y + 0.022, ny - 0.185)
        y_end = ny - 0.055
        while y_cur < y_end:
            bm = (c_line[:, 1] >= y_cur) & (c_line[:, 1] < y_cur + step_y)
            if int(bm.sum()) >= 3:
                bins_y.append(y_cur + 0.5 * step_y)
                bins_z.append(float(np.median(c_line[bm, 2])))
            y_cur += step_y
        if len(bins_y) >= 5:
            by, bz = np.array(bins_y), np.array(bins_z)
            best_dip, best_y = 0.0, None
            for i in range(2, len(by) - 2):
                dip = 0.5 * (bz[i - 2] + bz[i + 2]) - bz[i]
                if dip > best_dip and max(chin_y + 0.028, ny - 0.170) <= by[i] <= (ny - 0.075):
                    best_dip = dip
                    best_y = float(by[i])
            if best_y is not None and best_dip > 0.0020:
                mouth_y = best_y
                mouth_bottom_y = best_y
                source_tag = "depth_dip"

    if mouth_y is None:
        face_lower = max(0.11, ny - chin_y)
        mouth_y = chin_y + face_lower * 0.45
        mouth_bottom_y = mouth_y
        source_tag = "ratio_fallback"

    # === 统一由真实嘴缝下沿向下偏移清晰但紧凑的下嘴唇厚度（对齐莱万汀黄金标准！） ===
    # 让所有脸型无论鼻嘴距长短，下唇阴影中心都稳定在嘴缝下沿下方 0.0195~0.0222，
    # 配合略微扁润秀气的月牙半高（lip_ry_scale≈0.84），在阴影上沿与嘴缝间留出 ~0.013 的精致下嘴唇亮带，
    # 彻底消除偏下感与圆胖感！
    d_nm = max(0.075, ny - mouth_y)
    lip_offset = float(np.clip(d_nm * 0.175, 0.0192, 0.0222))
    lip_y = mouth_bottom_y - lip_offset

    # 下巴底缘安全护栏：防止掉到下巴尖之外（取更宽深度范围的真实下巴底缘）
    c_chin = pts[(np.abs(pts[:, 0] - 0.5) < 0.028) & (pts[:, 2] > z_nose - 0.18)]
    true_chin_y = float(np.percentile(c_chin[:, 1], 2)) if len(c_chin) > 10 else chin_y
    true_chin_y = min(true_chin_y, chin_y)
    lip_y = float(np.clip(lip_y, max(0.030, true_chin_y + 0.016), mouth_bottom_y - 0.0185))
    mouth_y = float(np.clip(mouth_y, lip_y + 0.0185, ny - 0.050))

    return mouth_y, mouth_bottom_y, lip_y, mouth_width, source_tag


def _parse_tri_v_offsets(raw):
    """解析倒三角 3 个可手捏角点（外上角/内上角/下尖）的归一化偏移 [[dx0,dy0],[dx1,dy1],[dx2,dy2]]。"""
    zero = [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]
    if not raw:
        return zero
    if isinstance(raw, (list, tuple)) and len(raw) == 3:
        try:
            return [[float(np.clip(p[0], -0.10, 0.10)), float(np.clip(p[1], -0.10, 0.10))] for p in raw]
        except Exception:
            return zero
    if isinstance(raw, str):
        try:
            arr = json.loads(raw)
            if isinstance(arr, list) and len(arr) == 3:
                return [[float(np.clip(p[0], -0.10, 0.10)), float(np.clip(p[1], -0.10, 0.10))] for p in arr]
        except Exception:
            pass
    return zero


def build_sdf_project_auto(face, out_base="", resolution=2048, eyes=None, mouth=None, tweaks=None):
    """根据实测 3D 鼻尖高度、真实嘴缝拓扑/口腔位置与脸宽比例自适应生成通用 v4 13 帧关键帧并做零冲突预检。
    100% 纯内置 NumPy 引擎驱动，零外部插件依赖。"""
    eng = sdf_engine
    tw = tweaks or {}
    en_tri = bool(tw.get("tri_enabled", True))
    en_nose = bool(tw.get("nose_enabled", True))
    en_mouth = bool(tw.get("mouth_enabled", True))
    tw_tri_dy = float(tw.get("tri_dy", 0.0))
    tw_tri_dx = float(tw.get("tri_dx", 0.0))
    tw_tri_scale = float(np.clip(tw.get("tri_scale", 1.0), 0.20, 1.80))
    tw_tri_v = _parse_tri_v_offsets(tw.get("tri_v_offsets"))
    tw_nose_dy = float(tw.get("nose_dy", 0.0))
    tw_nose_scale = float(np.clip(tw.get("nose_scale", 1.0), 0.20, 1.80))
    tw_mouth_dy = float(tw.get("mouth_dy", 0.0))
    tw_mouth_scale = float(np.clip(tw.get("mouth_scale", 1.0), 0.20, 1.80))

    pts = face.projected.reshape(-1, 3)
    front_pts = pts[pts[:, 2] > -0.02]
    if len(front_pts) < 50:
        front_pts = pts
    px_min, px_max = float(front_pts[:, 0].min()), float(front_pts[:, 0].max())
    x_span = max(0.45, px_max - px_min)

    # 鼻尖搜索严格限定在中庭真实鼻区 y ∈ (0.15, 0.42)，彻底杜绝大额头角色在 y≈0.55 处比小鼻尖更前凸导致的“额头当鼻尖”误判
    c_mask = (np.abs(pts[:, 0] - 0.5) < 0.04) & (pts[:, 1] > 0.15) & (pts[:, 1] < 0.42)
    if np.any(c_mask):
        c_idx = np.where(c_mask)[0]
        bi = c_idx[int(np.argmax(pts[c_idx, 2]))]
        ny = float(np.clip(pts[bi, 1], 0.19, 0.39))
    else:
        ny = 0.32

    sx_ratio = float(np.clip(x_span / 0.914, 0.56, 1.00))
    xs_scale = 0.92 * sx_ratio
    dy = ny - 0.3295

    c_line = pts[(np.abs(pts[:, 0] - 0.5) < 0.028) & (pts[:, 2] > -0.02)]
    z_nose = float(c_line[:, 2].max()) if len(c_line) else 0.3
    front_c = c_line[c_line[:, 2] > z_nose - 0.14] if len(c_line) else c_line
    chin_y = float(np.percentile(front_c[:, 1], 3)) if len(front_c) > 10 else 0.05
    chin_y = float(np.clip(chin_y, 0.03, ny - 0.11))

    mouth_y, mouth_bottom_y, lip_y, mouth_width, mouth_src = _detect_mouth_and_lip_y(face, ny, z_nose, chin_y, mouth=mouth)
    eye_info = _detect_eye_bounds(face, ny, z_nose, eyes=eyes)
    # 对齐莱万汀的精致扁月牙形状，并按角色真实嘴宽适度自适应下唇阴影宽度（小嘴精致、宽嘴舒展）
    lip_gap = max(0.018, mouth_bottom_y - lip_y)
    lip_ry_scale = float(np.clip(lip_gap / 0.0255, 0.76, 0.88))
    if mouth_width is not None and mouth_width > 0.025:
        mw_scale = float(np.clip(mouth_width / 0.088, 0.80, 1.08))
    else:
        mw_scale = max(sx_ratio, 0.90)
    lip_rx_scale = float(np.clip(mw_scale * (0.5 + 0.5 * max(sx_ratio, 0.88)), 0.78, 1.06)) * tw_mouth_scale
    lip_y = float(np.clip(lip_y + tw_mouth_dy, 0.025, min(0.45, mouth_bottom_y + 0.12)))
    nsy = ny - 0.0205 + tw_nose_dy
    nhy = ny - 0.0085 + tw_nose_dy

    y_mid_hi = min(0.56, max(ny + 0.12, eye_info["eye_top_y"] - 0.02))
    y_nose_top = ny + 0.006
    y_under_nose = max(mouth_y + 0.020, min(ny - 0.042, 0.5 * (ny + mouth_y)))
    y_chin = max(0.015, min(chin_y + 0.01, lip_y - 0.042))
    Y_LEVELS = [1.23, 0.85, 0.58, y_mid_hi, y_nose_top, y_under_nose, mouth_y, y_chin, -0.23]

    def mp(x, y, mode="AUTO", left=None, right=None):
        return eng.make_point(x, y, mode=mode, left=left, right=right)

    def sx(base_xs):
        return [round(0.50 + (x - 0.50) * xs_scale, 4) for x in base_xs]

    def sx_one(x):
        return 0.50 + (x - 0.50) * sx_ratio

    # === 按角色真实下眼眶、眼宽、中庭高度与 3D 物理纵横比自适应生成眼角倒三角 ===
    # 关键几何修正：归一化 X/Y 分别除以 alignment["width"] 与 alignment["height"]。
    # 对精灵耳等宽包围盒角色（如 width/height > 1.3），必须乘上真实 3D 物理纵横比 aspect_wh，
    # 才能保证映射到 3D 人脸皮肤上的真实视觉高宽比恒定为通用黄金比例 [0.58, 0.66]！
    al_w = float(face.alignment.get("width", 1.0))
    al_h = max(float(face.alignment.get("height", 1.0)), 1e-5)
    aspect_wh = float(np.clip(al_w / al_h, 0.65, 1.80))

    eye_bot = eye_info["eye_bot_y"]
    eye_x_out = eye_info["eye_x_out"]
    eye_x_in = eye_info["eye_x_in"]
    eye_w = max(0.070, eye_x_in - eye_x_out)
    cheek_h = max(0.070, eye_bot - mouth_y)

    # 顶边按中庭相对比例在真实下眼眶下方留出清爽一点点间距（放宽上限至 0.54 兼容带脖子高眼位模型）
    eye_gap = float(np.clip(cheek_h * 0.055, 0.0070, 0.0120))
    tri_top_y = float(np.clip(eye_bot - eye_gap, min(eye_bot - eye_gap, mouth_y + cheek_h * 0.88), 0.54))

    # 主阴影 prog=0.35 在眼颊区间的真实内侧安全边界（随前脸宽度 xs_scale 自适应）
    safe_inner_x = 0.50 + (0.376 - 0.50) * xs_scale

    # 期望水平宽度：贴合真实眼宽（0.90x），并保证窄眼眶/长脸角色下限饱满大气
    min_w = 0.095 * sx_ratio
    max_w = 0.205 * max(sx_ratio, 0.72)
    desired_w = float(np.clip(max(eye_w * 0.90, 0.182 * sx_ratio), min_w, max_w))

    # 期望高度：按中庭高度 cheek_h 的 60% 舒展取值，并与真实 3D 物理宽度 (desired_w * aspect_wh) 联动锁黄金高宽比！
    phys_w_est = desired_w * aspect_wh
    raw_h = float(np.clip(cheek_h * 0.60, 0.054, 0.118))
    tri_h = float(np.clip(raw_h, min(raw_h, phys_w_est * 0.58), phys_w_est * 0.66))
    # 下尖距离嘴缝留出至少 24% 中庭高度（相对比例，Q版小脸不再缩水）
    tri_bot_y = max(mouth_y + cheek_h * 0.24, tri_top_y - tri_h)
    tri_h = max(0.048, tri_top_y - tri_bot_y)
    # 反向按真实 3D 物理高宽比 [0.58, 0.66] 精修归一化宽度 tri_w！
    tri_w = float(np.clip(desired_w, tri_h / (0.66 * aspect_wh), tri_h / (0.58 * aspect_wh)))

    # 让倒三角重心稳稳对准真实瞳孔略偏内（避免向鬓角外漂！）
    eye_cx = 0.5 * (eye_x_out + eye_x_in)
    target_v1 = min(safe_inner_x, max(eye_x_in - 0.01 * eye_w, eye_cx + 0.44 * tri_w))
    v1_x = float(np.clip(target_v1, 0.50 - 0.22 * sx_ratio, safe_inner_x))
    v0_x = max(0.145 * sx_ratio, v1_x - tri_w)
    tri_w = v1_x - v0_x

    # 外边舒展、内边略收的经典二次元斜倒三角重心（64% 偏内 + 外上角微垂 17%），并叠加整体微调 + 3 个可手捏角点自由偏移
    v0_x += tw_tri_dx
    v1_x += tw_tri_dx
    v2_x = v0_x + 0.64 * tri_w
    tri_top_y += tw_tri_dy
    tri_bot_y += tw_tri_dy
    v0_y = tri_top_y - min(0.019, tri_h * 0.17)
    v1_y = tri_top_y
    v2_y = tri_bot_y

    base_tri_verts = [[v0_x, v0_y], [v1_x, v1_y], [v2_x, v2_y]]
    tri_verts = [
        [float(np.clip(base_tri_verts[i][0] + tw_tri_v[i][0], 0.04, safe_inner_x + 0.055)),
         float(np.clip(base_tri_verts[i][1] + tw_tri_v[i][1], 0.08, 0.72))]
        for i in range(3)
    ]
    has_v_edit = any(abs(p[0]) > 1e-4 or abs(p[1]) > 1e-4 for p in tw_tri_v)
    if has_v_edit:
        tri_anchor = (
            float((tri_verts[0][0] + tri_verts[1][0] + tri_verts[2][0]) / 3.0),
            float((tri_verts[0][1] + tri_verts[1][1] + tri_verts[2][1]) / 3.0),
        )
    else:
        tri_anchor = (v0_x + 0.60 * tri_w, tri_top_y - tri_h * 0.28)

    def make_droplet(cx_raw, cy, rx, ry, top_shift_x=0.008, top_pinch=0.72):
        # MRelay：贴着鼻梁的小楔形，不是离开鼻尖的圆点
        wide = 1.7 * rx * sx_ratio * tw_nose_scale
        high = 0.8 * ry * tw_nose_scale
        pts_l = [
            (0.503,               cy + high * 1.05),
            (0.503,               cy - high * 0.45),
            (0.503 - wide * 0.45, cy - high * 0.80),
            (0.503 - wide,        cy - high * 0.42),
            (0.503 - wide * 0.55, cy + high * 0.25),
        ]
        return {"id": eng.uid(), "name": "Nose Shadow", "closed": True, "operation": "ADD", "enabled": True,
                "points": [mp(x, y) for x, y in pts_l]}

    def make_filleted_triangle(scale=1.0, fillet=0.31):
        scale = scale * tw_tri_scale
        verts = np.array(tri_verts, dtype=float)
        ax, ay = tri_anchor
        verts = np.array([[ax + (x - ax) * scale, ay + (y - ay) * scale] for x, y in verts])
        pts_l = []
        fillets = [fillet * 0.96, fillet * 1.04, fillet * 1.08]
        n = len(verts)
        for i in range(n):
            p_prev, p_curr, p_next = verts[(i - 1) % n], verts[i], verts[(i + 1) % n]
            f = min(0.42, fillets[i])
            a = p_curr + (p_prev - p_curr) * f
            b = p_curr + (p_next - p_curr) * f
            h_a_left = (p_prev - p_curr) * (0.20 * max(0.05, 1.0 - 2.0 * f))
            h_a_right = (p_curr - a) * 0.66
            h_b_left = (p_curr - b) * 0.66
            h_b_right = (p_next - p_curr) * (0.20 * max(0.05, 1.0 - 2.0 * f))
            pts_l.append(mp(a[0], a[1], mode="FREE", left=h_a_left.tolist(), right=h_a_right.tolist()))
            pts_l.append(mp(b[0], b[1], mode="FREE", left=h_b_left.tolist(), right=h_b_right.tolist()))
        return {"id": eng.uid(), "name": "Under-Eye Triangle", "closed": True, "operation": "REMOVE", "enabled": True, "points": pts_l}

    def make_under_lip_shadow(cx_raw, cy, rx, ry):
        cx = sx_one(cx_raw)
        rx_s = rx * lip_rx_scale
        ry_s = ry * lip_ry_scale
        pts_l = [
            (cx,              cy + ry_s * 0.65),
            (cx + rx_s * 0.82, cy + ry_s * 0.48),
            (cx + rx_s * 0.96, cy - ry_s * 0.12),
            (cx + rx_s * 0.55, cy - ry_s * 0.95),
            (cx,              cy - ry_s * 1.00),
            (cx - rx_s * 0.62, cy - ry_s * 0.85),
            (cx - rx_s * 0.98, cy - ry_s * 0.08),
            (cx - rx_s * 0.80, cy + ry_s * 0.50),
        ]
        return {"id": eng.uid(), "name": "Under-Lip Shadow", "closed": True, "operation": "ADD", "enabled": True,
                "points": [mp(x, y) for x, y in pts_l]}

    def make_highlight_bean(cx_raw, cy, rx, ry):
        cx = sx_one(cx_raw)
        rx_s = rx * sx_ratio
        pts_l = [
            (cx - rx_s * 0.12, cy + ry * 1.00),
            (cx + rx_s * 0.90, cy + ry * 0.46),
            (cx + rx_s * 0.96, cy - ry * 0.48),
            (cx + rx_s * 0.04, cy - ry * 1.00),
            (cx - rx_s * 0.90, cy - ry * 0.46),
            (cx - rx_s * 0.82, cy + ry * 0.46),
        ]
        return {"id": eng.uid(), "name": "Nose Highlight", "closed": True, "operation": "REMOVE", "enabled": True,
                "points": [mp(x, y) for x, y in pts_l]}

    KF_SPECS = [
        (0.00, [-0.20]*9, []),
        (0.09, sx([-0.05, -0.02,  0.02,  0.05,  0.08,  0.11,  0.14,  0.18,  0.16]), []),
        (0.17, sx([ 0.04,  0.07,  0.10,  0.12,  0.15,  0.18,  0.22,  0.27,  0.25]), [
            make_droplet(0.471, nsy + 0.003, rx=0.018, ry=0.020, top_shift_x=0.006),
            make_under_lip_shadow(0.494, lip_y + 0.001, rx=0.016, ry=0.0065),
        ]),
        (0.26, sx([ 0.14,  0.17,  0.19,  0.20,  0.215, 0.245, 0.30,  0.35,  0.33]), [
            make_droplet(0.464, nsy, rx=0.033, ry=0.037, top_shift_x=0.010),
            make_under_lip_shadow(0.493, lip_y, rx=0.025, ry=0.0095),
        ]),
        (0.35, sx([ 0.29,  0.32,  0.36,  0.39,  0.405, 0.395, 0.405, 0.45,  0.44]), [
            make_droplet(0.462, nsy + 0.001, rx=0.039, ry=0.044, top_shift_x=0.011),
            make_under_lip_shadow(0.492, lip_y, rx=0.029, ry=0.0110),
            make_filleted_triangle(scale=1.00, fillet=0.31),
        ]),
        (0.44, sx([ 0.40,  0.42,  0.45,  0.45,  0.494, 0.494, 0.486, 0.488, 0.482]), [
            make_droplet(0.462, nsy + 0.001, rx=0.040, ry=0.045, top_shift_x=0.011),
            make_under_lip_shadow(0.492, lip_y, rx=0.031, ry=0.0115),
            make_filleted_triangle(scale=0.92, fillet=0.32),
        ]),
        (0.52, sx([ 0.46,  0.48,  0.505, 0.500, 0.508, 0.518, 0.510, 0.508, 0.502]), [
            make_under_lip_shadow(0.492, lip_y, rx=0.032, ry=0.0120),
            make_filleted_triangle(scale=0.66, fillet=0.33),
        ]),
        (0.58, sx([ 0.52,  0.535, 0.560, 0.550, 0.538, 0.562, 0.560, 0.548, 0.538]), [
            make_filleted_triangle(scale=0.28, fillet=0.34),
        ]),
        (0.65, sx([ 0.59,  0.61,  0.635, 0.615, 0.600, 0.618, 0.615, 0.592, 0.582]), [
            make_highlight_bean(0.519, nhy + 0.010, rx=0.012, ry=0.034),
        ]),
        (0.73, sx([ 0.69,  0.71,  0.735, 0.710, 0.688, 0.698, 0.688, 0.655, 0.645]), [
        ]),
        (0.82, sx([ 0.80,  0.82,  0.835, 0.820, 0.798, 0.790, 0.770, 0.730, 0.740]), [
        ]),
        (0.90, sx([ 0.92,  0.93,  0.94,  0.93,  0.91,  0.89,  0.86,  0.82,  0.86]), []),
        (1.00, [1.20]*9, []),
    ]

    # 对窄前脸（如精灵耳）或低模脸部网格适度提高平滑度，避免倒三角边缘在稀疏多边形折弯处出现锯齿/坑洼感
    smoothing_val = 2.5 if (sx_ratio < 0.72 or len(face.triangles) < 3200) else 1.8

    # MRelay：edge 是交界线随脸型弯曲的程度，0 为直线
    edge = float(np.clip(tw.get("edge", 1.0), 0.0, 1.5))
    ltr_frames = []
    for prog, xs, extras in KF_SPECS:
        middle = float(np.mean(xs[1:-1]))
        xs = [middle + (x - middle) * edge for x in xs]
        main = {"id": eng.uid(), "name": "Main boundary", "closed": False, "operation": "ADD", "enabled": True,
                "points": [mp(x, y) for x, y in zip(xs, Y_LEVELS)]}
        filtered = []
        for ex in extras:
            nm = ex.get("name", "")
            if nm == "Under-Eye Triangle" and not en_tri:
                continue
            if nm in ("Nose Shadow", "Nose Highlight") and not en_nose:
                continue
            if nm == "Under-Lip Shadow" and not en_mouth:
                continue
            filtered.append(ex)
        ltr_frames.append({"id": eng.uid(), "progress": float(prog), "contours": [main] + filtered})

    proj = eng.build_project_dict(
        face.reference, face.alignment, ltr_frames,
        resolution=int(resolution), output=out_base,
        smoothing=smoothing_val, padding=8, bit_depth=16, mirror_sweeps=True,
        landmarks={"nose": [0.5, round(ny, 4)], "mouth": [0.5, round(mouth_y, 4)], "chin": [0.5, 0.04]},
    )

    return proj, {
        "ny": round(ny, 4),
        "sx_ratio": round(sx_ratio, 3),
        "mouth_y": round(mouth_y, 4),
        "mouth_bottom_y": round(mouth_bottom_y, 4),
        "mouth_width": round(mouth_width, 4) if mouth_width is not None else None,
        "lip_y": round(lip_y, 4),
        "mouth_src": mouth_src,
        "eye_bot_y": round(eye_bot, 4),
        "tri_top_y": round(tri_top_y, 4),
        "tri_h": round(tri_h, 4),
        "tri_verts": [[round(p[0], 5), round(p[1], 5)] for p in tri_verts],
        "tri_anchor": [round(tri_anchor[0], 5), round(tri_anchor[1], 5)],
        "eye_src": eye_info["src"],
    }

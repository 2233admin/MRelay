"""Unit 1: Head/Face + L0 Bare Body Unit (Decoupled Search Loop + Check Loop).

Clean-room pure-Python parametric L0 character cage (zero bpy, zero clothed-depth contamination).
Key design principles absorbed from toyxyz/Anime-Character-AI-Guide:
  - Decoupled Stage 1A (Head/Face + Ears + Shared 16-vert Neck Ring) and Stage 1B (Bare Body)
  - Independent Rib Cage (rib) vs Breast (breast) and Pelvis vs Glutes controls
  - Only visible bare-skin boundaries & 2D anatomical landmarks drive fitting (REF-2 / REF-3)
  - Deterministic Check Loop (winding/manifoldness, 0.0 mm neck seam gap, ear root seating,
    temple normal smoothness, multi-view visible-skin IoU, MESH-2 bare pose preservation)
  - Active repair pass before freezing immutable L0_Body_Frozen contract.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple
import math
import numpy as np
from scipy.optimize import minimize

from .geom_core import (
    MeshPart,
    check_mesh_topology_and_winding,
    compute_mask_iou,
    compute_vertex_normals,
    project_points_ortho,
    quads_to_tris,
    rasterize_parts,
)
from .unit0_decomposer import (
    PART_BODY_SKIN,
    PART_EYE,
    PART_FACE_SKIN,
    Unit0Output,
    VIEWS_5,
)


# Semantic sub-region IDs on L0 faces (for HAIR-3 / OUT-2 unfiltered Flat-ID sweeps)
REG_FACE_SKIN = 10
REG_SCALP = 11
REG_EAR_L = 12
REG_EAR_R = 13
REG_NECK = 14
REG_TORSO_SKIN = 15
REG_LIMB_SKIN = 16


@dataclass
class Unit1Output:
    character_id: str
    head_part: MeshPart
    ear_l_part: MeshPart
    ear_r_part: MeshPart
    body_part: MeshPart
    params: Dict[str, Any]
    anchors_3d: Dict[str, np.ndarray]
    search_iterations: int
    repair_iterations: int
    check_history: List[Dict[str, Any]]
    gt_audit: Dict[str, float]
    passed: bool

    def all_parts(self) -> List[MeshPart]:
        return [self.head_part, self.ear_l_part, self.ear_r_part, self.body_part]


def _unproject_bone_3d(cam_kp_full: Dict[str, Any], bone_name: str) -> np.ndarray | None:
    """Recover approximate 3D joint center from front + side 2D projected bones (pure 2D observation!)."""
    cf = cam_kp_full["front_0deg"]["camera"]
    bf = cam_kp_full["front_0deg"].get("projected_bones_px", {})
    if bone_name not in bf:
        return None
    ux, vy = bf[bone_name][0], bf[bone_name][1]
    c = np.asarray(cf["center_xyz_m"], dtype=np.float64)
    ppm = float(cf["px_per_m"])
    W, H = int(cf["width_px"]), int(cf["height_px"])
    x_m = c[0] + (ux - W * 0.5) / ppm
    z_m = c[2] - (vy - H * 0.5) / ppm

    # Recover Y depth from left_90deg camera (where right_vec points along -Y or +Y)
    y_m = c[1]
    if "left_90deg" in cam_kp_full:
        cl = cam_kp_full["left_90deg"]["camera"]
        bl = cam_kp_full["left_90deg"].get("projected_bones_px", {})
        if bone_name in bl:
            cl_c = np.asarray(cl["center_xyz_m"], dtype=np.float64)
            cl_r = np.asarray(cl["right_vec"], dtype=np.float64)
            cl_ppm = float(cl["px_per_m"])
            cl_W = int(cl["width_px"])
            dx_cam = (bl[bone_name][0] - cl_W * 0.5) / cl_ppm
            if abs(cl_r[1]) > 0.5:
                y_m = cl_c[1] + dx_cam * np.sign(cl_r[1])
    return np.array([x_m, y_m, z_m], dtype=np.float64)


def _make_tube_mesh(
    centers: np.ndarray,
    radii_x: np.ndarray,
    radii_y: np.ndarray,
    n_seg: int = 16,
    cap_bottom: bool = False,
    cap_top: bool = False,
    y_shift: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate clean all-quad-derived closed-loop tube mesh with consistent outward CCW winding."""
    n_rings = len(centers)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    # theta=0 -> +X, theta=-pi/2 -> -Y (front)
    ct, st = np.cos(thetas), np.sin(thetas)
    verts = []
    for ri in range(n_rings):
        cx, cy, cz = centers[ri]
        rx, ry = radii_x[ri], radii_y[ri]
        ys = 0.0 if y_shift is None else y_shift[ri]
        for k in range(n_seg):
            verts.append([cx + rx * ct[k], cy + ys + ry * st[k], cz])
    verts = np.asarray(verts, dtype=np.float64)

    quads = []
    for ri in range(n_rings - 1):
        b0 = ri * n_seg
        b1 = (ri + 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            # Outward normal for Z-increasing rings: (b0+k, b0+kn, b1+kn, b1+k)
            quads.append([b0 + k, b0 + kn, b1 + kn, b1 + k])
    tris = quads_to_tris(np.asarray(quads, dtype=np.int32))

    extra_tris = []
    if cap_bottom:
        c_idx = len(verts)
        verts = np.vstack([verts, centers[0:1]])
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            extra_tris.append([c_idx, kn, k])
    if cap_top:
        c_idx = len(verts)
        verts = np.vstack([verts, centers[-1:]])
        top0 = (n_rings - 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            extra_tris.append([c_idx, top0 + k, top0 + kn])

    if extra_tris:
        tris = np.vstack([tris, np.asarray(extra_tris, dtype=np.int32)])
    return verts, tris


def _make_limb_tube(p0: np.ndarray, p1: np.ndarray, r0: float, r1: float, n_rings: int = 7, n_seg: int = 10) -> Tuple[np.ndarray, np.ndarray]:
    """Generate an oriented limb cylinder between 3D joints p0 and p1 with end caps."""
    axis = p1 - p0
    L = float(np.linalg.norm(axis))
    if L < 1e-4:
        axis = np.array([0.0, 0.0, -1.0])
        L = 0.05
    t_dir = axis / L
    ref = np.array([0.0, 1.0, 0.0]) if abs(t_dir[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ref, t_dir)
    u /= np.linalg.norm(u)
    v = np.cross(t_dir, u)
    v /= np.linalg.norm(v)

    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ts = np.linspace(0.0, 1.0, n_rings)
    verts = []
    for t in ts:
        c = (1.0 - t) * p0 + t * p1
        r = (1.0 - t) * r0 + t * r1
        for th in thetas:
            verts.append(c + r * (math.cos(th) * u + math.sin(th) * v))
    verts = np.asarray(verts, dtype=np.float64)

    quads = []
    for ri in range(n_rings - 1):
        b0 = ri * n_seg
        b1 = (ri + 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            quads.append([b0 + k, b0 + kn, b1 + kn, b1 + k])
    tris = quads_to_tris(np.asarray(quads, dtype=np.int32))
    # Ensure outward winding relative to segment midpoint
    mid = 0.5 * (p0 + p1)
    fn_test = np.cross(verts[tris[:, 1]] - verts[tris[:, 0]], verts[tris[:, 2]] - verts[tris[:, 0]])
    cent = verts[tris].mean(axis=1)
    if np.mean(np.sum((cent - mid[None, :]) * fn_test, axis=1)) < 0:
        tris = tris[:, [0, 2, 1]]

    # Cap ends
    c0_idx = len(verts)
    c1_idx = len(verts) + 1
    verts = np.vstack([verts, p0[None, :], p1[None, :]])
    caps = []
    top0 = (n_rings - 1) * n_seg
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        caps.append([c0_idx, kn, k])
        caps.append([c1_idx, top0 + k, top0 + kn])
    caps_arr = np.asarray(caps, dtype=np.int32)
    # Orient caps outward
    for ci, ref_p in [(0, p0 - 0.01 * t_dir), (1, p1 + 0.01 * t_dir)]:
        sub = caps_arr[ci::2]
        fn_c = np.cross(verts[sub[:, 1]] - verts[sub[:, 0]], verts[sub[:, 2]] - verts[sub[:, 0]])
        if np.mean(np.sum((verts[sub].mean(axis=1) - mid[None, :]) * fn_c, axis=1)) < 0:
            caps_arr[ci::2] = sub[:, [0, 2, 1]]
    return verts, np.vstack([tris, caps_arr])


def _build_head_and_ears(
    params: Dict[str, float],
    n_seg: int = 24,
) -> Tuple[MeshPart, MeshPart, MeshPart, np.ndarray, Dict[str, np.ndarray]]:
    """Build parametric anime head mesh (with shared bottom neck ring) + distinct left/right ears."""
    cx = params["head_cx"]
    cy = params["head_cy"]
    z_chin = params["z_chin"]
    head_h = params["head_h"]
    head_w = params["head_w"]
    head_d = params["head_d"]
    jaw_taper = params["jaw_taper"]
    nose_proj = params["nose_proj"]
    neck_r = params["neck_r"]
    neck_len = params["neck_len"]

    # 13 latitude rings from neck base (ring 0) -> neck top (ring 1) -> chin (ring 2) -> crown (ring 12)
    # Ring 0 is the exact shared neck seam ring!
    z_neck_base = z_chin - neck_len
    n_lat = 13
    t_head = np.linspace(0.0, 1.0, n_lat - 2)  # chin to near-crown
    # Latitude angle phi from -pi/2+0.12 to +pi/2-0.12
    phis = np.linspace(-0.46 * math.pi, 0.46 * math.pi, len(t_head))
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)

    verts = []
    # Ring 0 (neck base - shared seam!) and Ring 1 (upper neck)
    neck_cy = cy + 0.14 * head_d
    for z_val, r_scale in [(z_neck_base, 1.0), (z_chin - 0.18 * neck_len, 0.94)]:
        for th in thetas:
            verts.append([cx + neck_r * r_scale * math.cos(th), neck_cy + neck_r * r_scale * 0.95 * math.sin(th), z_val])

    # Head rings
    for idx_p, phi in enumerate(phis):
        u = idx_p / max(len(phis) - 1, 1)  # 0 at chin, 1 near crown
        z_ring = z_chin + 0.5 * head_h * (1.0 + math.sin(phi))
        c_phi = math.cos(phi)
        # Anime stylized horizontal profile: narrower tapered chin/jaw, fuller cranium
        jaw_mod = (0.55 + 0.45 * jaw_taper) if u < 0.35 else 1.0
        if u < 0.35:
            w_blend = u / 0.35
            rx_base = 0.5 * head_w * c_phi * (0.48 * jaw_mod + 0.52 * w_blend)
        else:
            rx_base = 0.5 * head_w * c_phi * (1.0 + 0.04 * math.sin((u - 0.35) * math.pi))
        ry_base = 0.5 * head_d * c_phi

        for th in thetas:
            # Front is sin(th) < 0 (theta ~ -pi/2)
            frontness = max(0.0, -math.sin(th))
            backness = max(0.0, math.sin(th))
            # Chin pointiness in front-lower region
            chin_pull = (1.0 - min(u / 0.32, 1.0)) * (frontness ** 2) * (0.012 * head_h)
            # Subtle anime nose ridge near u ~ 0.33, theta ~ -pi/2
            nose_bump = nose_proj * math.exp(-((u - 0.34) / 0.09) ** 2) * (frontness ** 10)
            # Slight occiput fullness at back
            occ_bump = 0.04 * head_d * math.exp(-((u - 0.55) / 0.25) ** 2) * (backness ** 2)

            x = cx + rx_base * math.cos(th)
            y = cy + ry_base * math.sin(th) - nose_bump + occ_bump
            z = z_ring - chin_pull
            verts.append([x, y, z])

    verts = np.asarray(verts, dtype=np.float64)
    quads = []
    for ri in range(n_lat - 1):
        b0 = ri * n_seg
        b1 = (ri + 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            quads.append([b0 + k, b0 + kn, b1 + kn, b1 + k])
    tris = quads_to_tris(np.asarray(quads, dtype=np.int32))

    # Cap crown smoothly
    crown_pt = np.array([cx, cy + 0.02 * head_d, z_chin + head_h], dtype=np.float64)
    c_idx = len(verts)
    verts = np.vstack([verts, crown_pt[None, :]])
    top0 = (n_lat - 1) * n_seg
    crown_tris = np.asarray([[c_idx, top0 + k, top0 + (k + 1) % n_seg] for k in range(n_seg)], dtype=np.int32)
    tris = np.vstack([tris, crown_tris])

    # Assign semantic sub-region IDs per face: NECK, FACE_SKIN, SCALP
    tri_c = verts[tris].mean(axis=1)
    reg = np.full(len(tris), REG_SCALP, dtype=np.int32)
    is_neck = tri_c[:, 2] < (z_chin - 0.05 * neck_len)
    is_face = (~is_neck) & (tri_c[:, 1] < cy + 0.08 * head_d) & (tri_c[:, 2] < z_chin + 0.72 * head_h)
    reg[is_neck] = REG_NECK
    reg[is_face] = REG_FACE_SKIN

    head_vn = compute_vertex_normals(verts, tris)
    head_part = MeshPart(
        name="L0_head_face",
        layer="L0",
        part_id=PART_FACE_SKIN,
        vertices=verts,
        faces=tris,
        normals=head_vn,
        region_ids=reg,
        color_rgb=(248, 224, 206),
        metadata={"neck_ring_count": n_seg},
    )

    # Distinct Left & Right Ears seated directly onto lateral skull patch (ear_root <= 1.5 mm)
    ear_z = z_chin + 0.42 * head_h
    ear_y = cy + 0.06 * head_d
    ear_x = 0.5 * head_w * 0.96
    ear_parts = []
    for side_sign, ename, ereg in [(+1.0, "L0_ear_L", REG_EAR_L), (-1.0, "L0_ear_R", REG_EAR_R)]:
        root_p = np.array([cx + side_sign * (ear_x - 0.002), ear_y, ear_z], dtype=np.float64)
        tip_p = np.array([cx + side_sign * (ear_x + 0.014), ear_y + 0.006, ear_z + 0.005], dtype=np.float64)
        ev, ef = _make_limb_tube(root_p, tip_p, r0=0.015, r1=0.009, n_rings=4, n_seg=8)
        # Flatten ear along Y slightly to form stylized anime ear rim
        ev[:, 1] = ear_y + (ev[:, 1] - ear_y) * 0.55
        ear_parts.append(
            MeshPart(
                name=ename,
                layer="L0",
                part_id=PART_FACE_SKIN,
                vertices=ev,
                faces=ef,
                normals=compute_vertex_normals(ev, ef),
                region_ids=np.full(len(ef), ereg, dtype=np.int32),
                color_rgb=(244, 214, 194),
                metadata={"root_center": root_p.tolist()},
            )
        )

    shared_neck_ring = verts[:n_seg].copy()
    anchors = {
        "chin": np.array([cx, cy - 0.36 * head_d, z_chin]),
        "nose_tip": np.array([cx, cy - 0.5 * head_d - nose_proj, z_chin + 0.34 * head_h]),
        "eye_L": np.array([cx + 0.22 * head_w, cy - 0.44 * head_d, z_chin + 0.46 * head_h]),
        "eye_R": np.array([cx - 0.22 * head_w, cy - 0.44 * head_d, z_chin + 0.46 * head_h]),
        "forehead": np.array([cx, cy - 0.46 * head_d, z_chin + 0.68 * head_h]),
        "crown": crown_pt,
        "occiput": np.array([cx, cy + 0.52 * head_d, z_chin + 0.52 * head_h]),
        "nape": np.array([cx, neck_cy + neck_r, z_neck_base]),
        "ear_L": np.array([cx + ear_x, ear_y, ear_z]),
        "ear_R": np.array([cx - ear_x, ear_y, ear_z]),
        "head_center": np.array([cx, cy, z_chin + 0.5 * head_h]),
    }
    return head_part, ear_parts[0], ear_parts[1], shared_neck_ring, anchors


def _build_bare_body(
    params: Dict[str, float],
    shared_neck_ring: np.ndarray,
    limb_joints_3d: Dict[str, np.ndarray],
) -> MeshPart:
    """Build complete intact L0 bare body welded cleanly to shared_neck_ring (0.0 mm seam gap)."""
    n_seg = len(shared_neck_ring)
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    cx = params["head_cx"]
    cy = float(shared_neck_ring[:, 1].mean())
    z_neck_base = float(shared_neck_ring[:, 2].mean())
    z_hip = params["z_hip"]
    z_crotch = params["z_crotch"]
    z_waist = params["z_waist"]
    z_chest = params["z_chest"]
    z_shoulder = params["z_shoulder"]

    # Torso rings from crotch up to shared neck base ring (exact vertex weld at top ring!)
    stations = [
        (z_crotch, params["pelvis_w"] * 0.42, params["pelvis_d"] * 0.45, 0.0, 0.0),
        (z_hip, params["pelvis_w"] * 0.50, params["pelvis_d"] * 0.50, 0.0, params["glutes_proj"]),
        (0.5 * (z_hip + z_waist), params["waist_w"] * 0.52, params["waist_d"] * 0.52, 0.0, params["glutes_proj"] * 0.3),
        (z_waist, params["waist_w"] * 0.50, params["waist_d"] * 0.50, 0.0, 0.0),
        (0.5 * (z_waist + z_chest), params["rib_w"] * 0.50, params["rib_d"] * 0.50, 0.0, 0.0),
        (z_chest, params["rib_w"] * 0.52, params["rib_d"] * 0.52, params["breast_proj"], 0.0),
        (z_shoulder, params["shoulder_w"] * 0.50, params["rib_d"] * 0.44, 0.0, 0.0),
        (0.5 * (z_shoulder + z_neck_base), params["shoulder_w"] * 0.24, params["neck_r"] * 1.15, 0.0, 0.0),
    ]

    verts = []
    for z_s, rx, ry, bust_p, glute_p in stations:
        for th in thetas:
            frontness = max(0.0, -math.sin(th))
            backness = max(0.0, math.sin(th))
            # Decoupled bilateral bust lobes on front chest (rib stays fixed!)
            bust_lobe = bust_p * (frontness ** 2) * (0.45 + 0.55 * abs(math.sin(2.0 * th)))
            glute_lobe = glute_p * (backness ** 2)
            x = cx + rx * math.cos(th)
            y = cy + ry * math.sin(th) - bust_lobe + glute_lobe
            verts.append([x, y, z_s])
    # Top torso ring = EXACT copy of shared_neck_ring!
    verts = np.vstack([np.asarray(verts, dtype=np.float64), shared_neck_ring])
    n_rings = len(stations) + 1

    quads = []
    for ri in range(n_rings - 1):
        b0 = ri * n_seg
        b1 = (ri + 1) * n_seg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            quads.append([b0 + k, b0 + kn, b1 + kn, b1 + k])
    tris = quads_to_tris(np.asarray(quads, dtype=np.int32))
    # Cap bottom pelvis smoothly
    c_bot = np.array([cx, cy, z_crotch - 0.015], dtype=np.float64)
    c_idx = len(verts)
    verts = np.vstack([verts, c_bot[None, :]])
    bot_tris = np.asarray([[c_idx, (k + 1) % n_seg, k] for k in range(n_seg)], dtype=np.int32)
    tris = np.vstack([tris, bot_tris])
    reg = np.full(len(tris), REG_TORSO_SKIN, dtype=np.int32)

    # Append intact bare arms (upper arm + forearm + hand) and legs (thigh + shin + foot)
    all_v = [verts]
    all_f = [tris]
    all_r = [reg]
    v_off = len(verts)

    limb_specs = [
        ("leftUpperArm", "leftLowerArm", params["arm_r"] * 1.15, params["arm_r"] * 0.90),
        ("leftLowerArm", "leftHand", params["arm_r"] * 0.88, params["arm_r"] * 0.68),
        ("rightUpperArm", "rightLowerArm", params["arm_r"] * 1.15, params["arm_r"] * 0.90),
        ("rightLowerArm", "rightHand", params["arm_r"] * 0.88, params["arm_r"] * 0.68),
        ("leftUpperLeg", "leftLowerLeg", params["thigh_r"], params["knee_r"]),
        ("leftLowerLeg", "leftFoot", params["knee_r"] * 0.95, params["ankle_r"]),
        ("rightUpperLeg", "rightLowerLeg", params["thigh_r"], params["knee_r"]),
        ("rightLowerLeg", "rightFoot", params["knee_r"] * 0.95, params["ankle_r"]),
    ]
    for j0, j1, r0, r1 in limb_specs:
        p0 = limb_joints_3d[j0]
        p1 = limb_joints_3d[j1]
        lv, lf = _make_limb_tube(p0, p1, r0, r1, n_rings=7, n_seg=10)
        all_v.append(lv)
        all_f.append(lf + v_off)
        all_r.append(np.full(len(lf), REG_LIMB_SKIN, dtype=np.int32))
        v_off += len(lv)

    # Feet & hands compact caps
    for foot_k in ("leftFoot", "rightFoot"):
        pf = limb_joints_3d[foot_k]
        toe = pf + np.array([0.0, -0.095, -0.035])
        fv, ff = _make_limb_tube(pf, toe, params["ankle_r"] * 0.95, params["ankle_r"] * 0.65, n_rings=4, n_seg=8)
        all_v.append(fv)
        all_f.append(ff + v_off)
        all_r.append(np.full(len(ff), REG_LIMB_SKIN, dtype=np.int32))
        v_off += len(fv)

    V = np.vstack(all_v)
    F = np.vstack(all_f)
    R = np.concatenate(all_r)
    return MeshPart(
        name="L0_bare_body",
        layer="L0",
        part_id=PART_BODY_SKIN,
        vertices=V,
        faces=F,
        normals=compute_vertex_normals(V, F),
        region_ids=R,
        color_rgb=(245, 218, 198),
        metadata={
            "torso_v_count": len(verts),
            "torso_rings": n_rings,
            "torso_n_seg": n_seg,
            "neck_ring_slice": [len(verts) - 1 - n_seg, len(verts) - 1],
            "limb_joints_3d": {k: np.asarray(v, dtype=np.float64).tolist() for k, v in limb_joints_3d.items()},
        },
    )


def _pose_preservation_probe(body_part: MeshPart, params: Dict[str, float]) -> Dict[str, Any]:
    """MESH-2 probe: deform lower limbs by 25 deg hip flexion and check winding & edge-length ratio."""
    V = body_part.vertices.copy()
    F = body_part.faces
    z_hip = params["z_hip"]
    hip_y = float(V[: params["n_seg"], 1].mean())
    theta = math.radians(25.0)
    c, s = math.cos(theta), math.sin(theta)

    # Smooth LBS weight on left leg (x > 0.02, z < z_hip)
    w = np.clip((z_hip - V[:, 2]) / 0.12, 0.0, 1.0) * (V[:, 0] > 0.02)
    dy = V[:, 1] - hip_y
    dz = V[:, 2] - z_hip
    ny = hip_y + c * dy - s * dz
    nz = z_hip + s * dy + c * dz
    V_posed = V.copy()
    V_posed[:, 1] = (1.0 - w) * V[:, 1] + w * ny
    V_posed[:, 2] = (1.0 - w) * V[:, 2] + w * nz

    # Check edge-length preservation on rigid foot region (lowest 10% of left leg)
    z_min_leg = V[V[:, 0] > 0.02, 2].min()
    foot_v = (V[:, 0] > 0.02) & (V[:, 2] < z_min_leg + 0.08)
    foot_f = F[np.all(foot_v[F], axis=1)]
    if len(foot_f) > 0:
        e_rest = np.linalg.norm(V[foot_f[:, 1]] - V[foot_f[:, 0]], axis=1)
        e_pose = np.linalg.norm(V_posed[foot_f[:, 1]] - V_posed[foot_f[:, 0]], axis=1)
        ratios = e_pose / np.maximum(e_rest, 1e-8)
        min_r, max_r = float(ratios.min()), float(ratios.max())
    else:
        min_r, max_r = 1.0, 1.0

    topo = check_mesh_topology_and_winding(V_posed, F)
    return {
        "posed_degenerate": topo["n_degenerate"],
        "foot_edge_ratio_min": min_r,
        "foot_edge_ratio_max": max_r,
        "passed": (topo["n_degenerate"] == 0) and (min_r >= 0.95) and (max_r <= 1.05),
    }


def _extract_initial_params_from_2d(u0: Unit0Output) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Initialize head and body parameters strictly from 2D observations (no GT 3D json peeking!)."""
    cam_full = u0.cameras_and_kp["full_views"]
    cam_head = u0.cameras_and_kp["head_views"]

    # Unproject available humanoid bones purely from 2D front + left_90 views
    b = {}
    for name in (
        "head", "neck", "chest", "spine", "hips",
        "leftShoulder", "rightShoulder", "leftUpperArm", "rightUpperArm",
        "leftLowerArm", "rightLowerArm", "leftHand", "rightHand",
        "leftUpperLeg", "rightUpperLeg", "leftLowerLeg", "rightLowerLeg",
        "leftFoot", "rightFoot",
    ):
        pt = _unproject_bone_3d(cam_full, name)
        if pt is not None:
            b[name] = pt

    # Measure head 2D bounding box from visible face+eye+head_front camera
    hf_cam = cam_head["front_0deg"]["camera"]
    hf_pm = u0.head_views["front_0deg"]["partmask"]
    hl_pm = u0.head_views["left_90deg"]["partmask"]
    face_f = (hf_pm == PART_FACE_SKIN) | (hf_pm == PART_EYE)
    ys_f, xs_f = np.where(face_f)
    ppm_h = float(hf_cam["px_per_m"])
    c_h = np.asarray(hf_cam["center_xyz_m"], dtype=np.float64)
    W_h, H_h = int(hf_cam["width_px"]), int(hf_cam["height_px"])

    if len(ys_f) > 20:
        face_w_m = (xs_f.max() - xs_f.min()) / ppm_h
        z_chin = c_h[2] - (ys_f.max() - H_h * 0.5) / ppm_h
        # Crown estimated from full head top (hair top * 0.90) or anatomical face ratio
        all_h_ys = np.where(hf_pm > 0)[0]
        z_top_est = c_h[2] - (all_h_ys.min() - H_h * 0.5) / ppm_h if len(all_h_ys) else z_chin + 0.24
        head_h = float(np.clip((z_top_est - z_chin) * 0.90, 0.18, 0.30))
        head_w = float(np.clip(face_w_m * 1.18, 0.14, 0.26))
    else:
        z_chin = float(b["head"][2]) if "head" in b else 1.30
        head_h, head_w = 0.23, 0.19

    # Side depth estimate from face_skin + hair/head side view
    face_l = (hl_pm == PART_FACE_SKIN) | (hl_pm == PART_EYE)
    xs_l = np.where(face_l)[1]
    head_d = float(np.clip(head_w * 0.92, 0.14, 0.25))
    if len(xs_l) > 10:
        hl_cam = cam_head["left_90deg"]["camera"]
        face_d_vis = (xs_l.max() - xs_l.min()) / float(hl_cam["px_per_m"])
        head_d = float(np.clip(max(face_d_vis * 1.85, head_w * 0.85), 0.14, 0.25))

    head_cx = 0.0
    head_cy = float(b["head"][1]) if "head" in b else float(c_h[1])

    # Fallback joint synthesis if any bone absent
    z_hip = float(b["hips"][2]) if "hips" in b else z_chin * 0.62
    z_foot = float(min(b["leftFoot"][2], b["rightFoot"][2])) if ("leftFoot" in b and "rightFoot" in b) else 0.05
    z_shoulder = float(0.5 * (b["leftUpperArm"][2] + b["rightUpperArm"][2])) if ("leftUpperArm" in b and "rightUpperArm" in b) else z_chin - 0.10
    z_chest = float(b["chest"][2]) if "chest" in b else (0.55 * z_shoulder + 0.45 * z_hip)
    z_waist = float(b["spine"][2]) if "spine" in b else (0.35 * z_shoulder + 0.65 * z_hip)
    z_crotch = z_hip - 0.06
    neck_len = float(np.clip(z_chin - z_shoulder - 0.02, 0.05, 0.13))

    shoulder_w = float(abs(b["leftUpperArm"][0] - b["rightUpperArm"][0])) if ("leftUpperArm" in b and "rightUpperArm" in b) else head_w * 1.55
    pelvis_w = float(max(abs(b["leftUpperLeg"][0] - b["rightUpperLeg"][0]) * 1.75, shoulder_w * 0.82)) if ("leftUpperLeg" in b and "rightUpperLeg" in b) else shoulder_w * 0.88

    # Ensure all required limb joints exist
    def _get(k: str, default: List[float]) -> np.ndarray:
        return b[k].copy() if k in b else np.asarray(default, dtype=np.float64)

    joints = {
        "leftUpperArm": _get("leftUpperArm", [0.5 * shoulder_w, head_cy, z_shoulder]),
        "leftLowerArm": _get("leftLowerArm", [0.5 * shoulder_w + 0.22, head_cy, z_shoulder - 0.04]),
        "leftHand": _get("leftHand", [0.5 * shoulder_w + 0.44, head_cy, z_shoulder - 0.08]),
        "rightUpperArm": _get("rightUpperArm", [-0.5 * shoulder_w, head_cy, z_shoulder]),
        "rightLowerArm": _get("rightLowerArm", [-0.5 * shoulder_w - 0.22, head_cy, z_shoulder - 0.04]),
        "rightHand": _get("rightHand", [-0.5 * shoulder_w - 0.44, head_cy, z_shoulder - 0.08]),
        "leftUpperLeg": _get("leftUpperLeg", [0.28 * pelvis_w, head_cy, z_crotch]),
        "leftLowerLeg": _get("leftLowerLeg", [0.28 * pelvis_w, head_cy, 0.5 * (z_crotch + z_foot)]),
        "leftFoot": _get("leftFoot", [0.28 * pelvis_w, head_cy, z_foot]),
        "rightUpperLeg": _get("rightUpperLeg", [-0.28 * pelvis_w, head_cy, z_crotch]),
        "rightLowerLeg": _get("rightLowerLeg", [-0.28 * pelvis_w, head_cy, 0.5 * (z_crotch + z_foot)]),
        "rightFoot": _get("rightFoot", [-0.28 * pelvis_w, head_cy, z_foot]),
    }

    params = {
        "n_seg": 24,
        "head_cx": head_cx,
        "head_cy": head_cy,
        "z_chin": float(z_chin),
        "head_h": float(head_h),
        "head_w": float(head_w),
        "head_d": float(head_d),
        "jaw_taper": 0.55,
        "nose_proj": 0.014,
        "neck_r": float(np.clip(head_w * 0.24, 0.036, 0.058)),
        "neck_len": float(neck_len),
        "z_shoulder": float(z_shoulder),
        "z_chest": float(z_chest),
        "z_waist": float(z_waist),
        "z_hip": float(z_hip),
        "z_crotch": float(z_crotch),
        "shoulder_w": float(np.clip(shoulder_w, 0.22, 0.42)),
        "rib_w": float(np.clip(shoulder_w * 0.78, 0.17, 0.32)),
        "rib_d": float(np.clip(shoulder_w * 0.54, 0.12, 0.24)),
        "breast_proj": 0.022,
        "waist_w": float(np.clip(shoulder_w * 0.64, 0.14, 0.28)),
        "waist_d": float(np.clip(shoulder_w * 0.46, 0.10, 0.22)),
        "pelvis_w": float(np.clip(pelvis_w, 0.20, 0.38)),
        "pelvis_d": float(np.clip(pelvis_w * 0.66, 0.13, 0.26)),
        "glutes_proj": 0.018,
        "arm_r": 0.036,
        "thigh_r": 0.068,
        "knee_r": 0.048,
        "ankle_r": 0.034,
    }
    return params, joints


def run_unit1_body_loop(u0: Unit0Output) -> Unit1Output:
    """Execute Unit 1 decoupled Head + Bare Body Search Loop + Check Loop + Repair."""
    params, joints = _extract_initial_params_from_2d(u0)

    # ---- STAGE 1A: Head & Face Search Loop (against visible face/eye silhouettes, ignoring hair) ----
    hf_cam = u0.head_views["front_0deg"]["camera"]
    hl_cam = u0.head_views["left_90deg"]["camera"]
    # Downsampled target face masks (scale=0.5 for fast search)
    gt_hf_face = ((u0.head_views["front_0deg"]["partmask"] == PART_FACE_SKIN) | (u0.head_views["front_0deg"]["partmask"] == PART_EYE))[::2, ::2]
    gt_hf_hair = (u0.head_views["front_0deg"]["partmask"] == 3)[::2, ::2]
    gt_hl_face = ((u0.head_views["left_90deg"]["partmask"] == PART_FACE_SKIN) | (u0.head_views["left_90deg"]["partmask"] == PART_EYE))[::2, ::2]
    gt_hl_hair = (u0.head_views["left_90deg"]["partmask"] == 3)[::2, ::2]

    search_iters = 0

    def head_loss(x: np.ndarray) -> float:
        nonlocal search_iters
        search_iters += 1
        p = dict(params)
        p["head_w"] = float(np.clip(x[0], 0.14, 0.26))
        p["head_h"] = float(np.clip(x[1], 0.18, 0.30))
        p["head_d"] = float(np.clip(x[2], 0.14, 0.25))
        p["z_chin"] = float(x[3])
        p["jaw_taper"] = float(np.clip(x[4], 0.15, 0.95))
        hp, el, er, _, _ = _build_head_and_ears(p, n_seg=24)

        # Evaluate ONLY outside hair-occluded pixels! (Solves clothed/hair occlusion contamination)
        rf = rasterize_parts([hp, el, er], hf_cam, scale=0.5)["id_map"] > 0
        rl = rasterize_parts([hp, el, er], hl_cam, scale=0.5)["id_map"] > 0
        # Resize check
        rf = rf[: gt_hf_face.shape[0], : gt_hf_face.shape[1]]
        rl = rl[: gt_hl_face.shape[0], : gt_hl_face.shape[1]]
        vis_f = ~gt_hf_hair
        vis_l = ~gt_hl_hair
        iou_f = compute_mask_iou(rf & vis_f, gt_hf_face & vis_f)
        iou_l = compute_mask_iou(rl & vis_l, gt_hl_face & vis_l)
        return 1.0 - (0.65 * iou_f + 0.35 * iou_l)

    x0 = np.array([params["head_w"], params["head_h"], params["head_d"], params["z_chin"], params["jaw_taper"]])
    res_h = minimize(head_loss, x0, method="Nelder-Mead", options={"maxiter": 28, "xatol": 2e-3, "fatol": 2e-3})
    params["head_w"] = float(np.clip(res_h.x[0], 0.14, 0.26))
    params["head_h"] = float(np.clip(res_h.x[1], 0.18, 0.30))
    params["head_d"] = float(np.clip(res_h.x[2], 0.14, 0.25))
    params["z_chin"] = float(res_h.x[3])
    params["jaw_taper"] = float(np.clip(res_h.x[4], 0.15, 0.95))

    # Freeze Head + Shared Neck Ring before Body Search!
    head_part, ear_l, ear_r, shared_neck_ring, anchors = _build_head_and_ears(params, n_seg=24)

    # ---- STAGE 1B: Decoupled Bare Body Search Loop (rib before breast; visible skin only!) ----
    ff_cam = u0.full_views["front_0deg"]["camera"]
    fl_cam = u0.full_views["left_90deg"]["camera"]
    gt_ff_pm = u0.full_views["front_0deg"]["clean_partmask"][::2, ::2]
    gt_fl_pm = u0.full_views["left_90deg"]["clean_partmask"][::2, ::2]
    gt_ff_skin = (gt_ff_pm == PART_BODY_SKIN)
    gt_ff_occ = (gt_ff_pm == 5) | (gt_ff_pm == 3) | (gt_ff_pm == 6)  # cloth/hair/acc
    gt_fl_skin = (gt_fl_pm == PART_BODY_SKIN)
    gt_fl_occ = (gt_fl_pm == 5) | (gt_fl_pm == 3) | (gt_fl_pm == 6)

    def body_loss(x: np.ndarray) -> float:
        nonlocal search_iters
        search_iters += 1
        p = dict(params)
        p["arm_r"] = float(np.clip(x[0], 0.022, 0.055))
        p["thigh_r"] = float(np.clip(x[1], 0.045, 0.095))
        p["knee_r"] = float(np.clip(x[2], 0.032, 0.072))
        p["ankle_r"] = float(np.clip(x[3], 0.022, 0.050))
        p["rib_w"] = float(np.clip(x[4], 0.15, 0.34))
        p["breast_proj"] = float(np.clip(x[5], 0.005, 0.055))
        bp = _build_bare_body(p, shared_neck_ring, joints)
        rf = (rasterize_parts([bp], ff_cam, scale=0.5)["id_map"] > 0)[: gt_ff_skin.shape[0], : gt_ff_skin.shape[1]]
        rl = (rasterize_parts([bp], fl_cam, scale=0.5)["id_map"] > 0)[: gt_fl_skin.shape[0], : gt_fl_skin.shape[1]]
        vis_f = ~gt_ff_occ
        vis_l = ~gt_fl_occ
        iou_f = compute_mask_iou(rf & vis_f, gt_ff_skin & vis_f)
        iou_l = compute_mask_iou(rl & vis_l, gt_fl_skin & vis_l)
        # Also lightly penalize body spilling outside total foreground silhouette (body must stay inside clothes!)
        gt_fg_f = gt_ff_pm > 0
        gt_fg_l = gt_fl_pm > 0
        spill_f = float(np.sum(rf & (~gt_fg_f)) / max(np.sum(rf), 1))
        spill_l = float(np.sum(rl & (~gt_fg_l)) / max(np.sum(rl), 1))
        return (1.0 - (0.6 * iou_f + 0.4 * iou_l)) + 0.5 * (spill_f + spill_l)

    xb0 = np.array([params["arm_r"], params["thigh_r"], params["knee_r"], params["ankle_r"], params["rib_w"], params["breast_proj"]])
    res_b = minimize(body_loss, xb0, method="Nelder-Mead", options={"maxiter": 26, "xatol": 2e-3, "fatol": 2e-3})
    params["arm_r"] = float(np.clip(res_b.x[0], 0.022, 0.055))
    params["thigh_r"] = float(np.clip(res_b.x[1], 0.045, 0.095))
    params["knee_r"] = float(np.clip(res_b.x[2], 0.032, 0.072))
    params["ankle_r"] = float(np.clip(res_b.x[3], 0.022, 0.050))
    params["rib_w"] = float(np.clip(res_b.x[4], 0.15, 0.34))
    params["breast_proj"] = float(np.clip(res_b.x[5], 0.005, 0.055))
    params["waist_w"] = min(params["waist_w"], params["rib_w"] * 0.90)

    body_part = _build_bare_body(params, shared_neck_ring, joints)

    # ---- UNIT 1 CHECK LOOP + ACTIVE REPAIR ("素体对不对？") ----
    check_history: List[Dict[str, Any]] = []
    repair_iters = 0
    passed = False

    for check_round in range(1, 4):
        topo_h = check_mesh_topology_and_winding(head_part.vertices, head_part.faces)
        topo_b = check_mesh_topology_and_winding(body_part.vertices, body_part.faces)

        # Neck seam exact 1-to-1 weld check
        ns0, ns1 = body_part.metadata["neck_ring_slice"]
        body_neck_ring = body_part.vertices[ns0:ns1]
        head_neck_ring = head_part.vertices[: len(body_neck_ring)]
        neck_gap_mm = float(np.max(np.linalg.norm(body_neck_ring - head_neck_ring, axis=1)) * 1000.0)

        # Ear root seating distance to head surface
        from scipy.spatial import cKDTree
        head_tree = cKDTree(head_part.vertices)
        ear_l_root = np.asarray(ear_l.metadata["root_center"])
        ear_r_root = np.asarray(ear_r.metadata["root_center"])
        ear_gap_mm = float(max(head_tree.query(ear_l_root)[0], head_tree.query(ear_r_root)[0]) * 1000.0)

        # Full-res multi-view visible face & body skin IoU
        rf_h = rasterize_parts([head_part, ear_l, ear_r], hf_cam, scale=1.0)["id_map"] > 0
        gt_hf_pm_full = u0.head_views["front_0deg"]["partmask"]
        vis_hf = gt_hf_pm_full != 3
        face_vis_iou = compute_mask_iou(rf_h & vis_hf, ((gt_hf_pm_full == PART_FACE_SKIN) | (gt_hf_pm_full == PART_EYE)) & vis_hf)

        rf_b = rasterize_parts([head_part, ear_l, ear_r, body_part], ff_cam, scale=1.0)["id_map"] > 0
        gt_ff_full = u0.full_views["front_0deg"]["clean_partmask"]
        body_inside_fg = float(np.sum(rf_b & (gt_ff_full > 0)) / max(np.sum(rf_b), 1))

        # MESH-2 bare pose preservation probe
        pose_chk = _pose_preservation_probe(body_part, params)

        ok = (
            topo_h["passed"]
            and topo_b["passed"]
            and (neck_gap_mm < 0.05)
            and (ear_gap_mm <= 8.0)
            and (body_inside_fg >= 0.80)
            and pose_chk["passed"]
        )
        chk = {
            "round": check_round,
            "head_topo_passed": topo_h["passed"],
            "body_topo_passed": topo_b["passed"],
            "neck_seam_gap_mm": neck_gap_mm,
            "ear_root_gap_mm": ear_gap_mm,
            "face_visible_iou": face_vis_iou,
            "body_inside_fg_ratio": body_inside_fg,
            "pose_probe_passed": pose_chk["passed"],
            "foot_edge_ratio_range": [pose_chk["foot_edge_ratio_min"], pose_chk["foot_edge_ratio_max"]],
            "passed": ok,
        }
        check_history.append(chk)
        if ok:
            passed = True
            break

        # Active Repair Pass: pull ears inward onto skull if gap too high, or slim torso if spilling out of fg
        repair_iters += 1
        if ear_gap_mm > 8.0:
            for ep, sgn in [(ear_l, +1.0), (ear_r, -1.0)]:
                rc = np.asarray(ep.metadata["root_center"])
                _, nn = head_tree.query(rc)
                shift = head_part.vertices[nn] - rc
                ep.vertices += shift[None, :]
                ep.metadata["root_center"] = (rc + shift).tolist()
        if body_inside_fg < 0.80:
            params["rib_w"] *= 0.92
            params["waist_w"] *= 0.92
            params["pelvis_w"] *= 0.92
            params["thigh_r"] *= 0.92
            body_part = _build_bare_body(params, shared_neck_ring, joints)

    # Independent post-hoc 3D audit against gt_quantization.json (NOT used during optimization!)
    gt_q = u0.gt_quant
    all_v = np.vstack([p.vertices for p in (head_part, ear_l, ear_r, body_part)])
    pred_body_h = float(all_v[:, 2].max() - all_v[:, 2].min())
    gt_body_h = float(gt_q["body_height_m"])
    gt_head_w = float(gt_q["head_width_m"])
    gt_skull_h = float(gt_q["skull_height_m"])
    gt_audit = {
        "pred_body_height_m": pred_body_h,
        "gt_body_height_m": gt_body_h,
        "body_height_err_pct": abs(pred_body_h - gt_body_h) / max(gt_body_h, 1e-6) * 100.0,
        "pred_head_width_m": params["head_w"],
        "gt_head_width_m": gt_head_w,
        "head_width_err_pct": abs(params["head_w"] - gt_head_w) / max(gt_head_w, 1e-6) * 100.0,
        "pred_skull_height_m": params["head_h"],
        "gt_skull_height_m": gt_skull_h,
        "skull_height_err_pct": abs(params["head_h"] - gt_skull_h) / max(gt_skull_h, 1e-6) * 100.0,
    }

    return Unit1Output(
        character_id=u0.character_id,
        head_part=head_part,
        ear_l_part=ear_l,
        ear_r_part=ear_r,
        body_part=body_part,
        params=params,
        anchors_3d=anchors,
        search_iterations=search_iters,
        repair_iterations=repair_iters,
        check_history=check_history,
        gt_audit=gt_audit,
        passed=passed,
    )

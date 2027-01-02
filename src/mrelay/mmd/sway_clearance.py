# SPDX-License-Identifier: GPL-3.0-only
"""Post-skin contact checks for the rigid ornaments in a supported skirt."""

import json

import bpy
import numpy as np
from mathutils.bvhtree import BVHTree

from .mesh_health import _read
from .sway_gravity_skirt import _unit


def _tree(points, faces):
    return BVHTree.FromPolygons(points.tolist(), faces, all_triangles=True)


def _anchors(rest, tri, cloth, plates, arm):
    """Bind the upper rim to a fixed barycentric point on the garment in rest pose."""
    faces = tri[cloth[tri].all(axis=1)]
    if not len(faces):
        return {}
    subset, indices = np.unique(faces, return_inverse=True)
    tree = _tree(rest[subset], indices.reshape(-1, 3).tolist())
    anchors = {}
    for name, (ids, _, axes, size) in plates.items():
        center = rest[ids].mean(axis=0)
        axis = axes[1] @ np.array(arm.data.bones[name].matrix_local.to_3x3()).T
        height = (rest[ids] - center) @ axis
        options = []
        for k in ids[height > 0.42 * size]:
            q, _, j, d = tree.find_nearest(rest[k])
            if j is None or d > size * 0.85:
                continue
            verts = faces[j]
            a, b, c = rest[verts]
            uv = np.linalg.lstsq(np.column_stack((b - a, c - a)), np.array(q) - a, rcond=1.0e-6)[0]
            w = np.array([1.0 - uv.sum(), *uv])
            score = d + 0.14 * np.linalg.norm(rest[k] - center - axis * size)
            options.append((score, verts, w, k))
        if not options:
            continue
        # Average contacts on the same small patch to suppress spikes from sharp pleats.
        best = sorted(options, key=lambda t: t[0])[:4]
        verts = np.concatenate([v for _, v, _, _ in best])
        w = np.concatenate([b for _, _, b, _ in best]) / len(best)
        cap = np.array([k for _, _, _, k in best])
        anchors[name] = (verts, w, w @ rest[verts] - center, cap)
    return anchors


def _write(track, arm, frames, locations):
    bag = track.strips[0].action.layers[0].strips[0].channelbags[0]
    for name, local in locations.items():
        path = arm.pose.bones[name].path_from_id("location")
        for j, vals in enumerate(local.T):
            curve = bag.fcurves.new(data_path=path, index=j)
            curve.keyframe_points.add(len(frames))
            curve.keyframe_points.foreach_set("co", np.column_stack((frames, vals)).astype("f").ravel())
            for key in curve.keyframe_points:
                key.interpolation = "LINEAR"
            curve.update()
    track.strips[0].action.update_tag()
    arm.update_tag()


def solve(root, arm, track, frames, inversion, stats, progress):
    row = next(r for r in json.loads(root["mr_sway_chains"])["meshes"] if "plates" in r)
    obj = bpy.context.scene.objects[row["name"]]
    mesh = obj.data
    mesh.calc_loop_triangles()
    tri = _read(mesh.loop_triangles, "vertices", 3).astype(int)
    rest = _read(mesh.vertices, "co", 3, np.float32)
    shape = np.array(arm.matrix_world.inverted() @ obj.matrix_world)
    rest = rest @ shape[:3, :3].T + shape[:3, 3]
    ornament = np.zeros(len(rest), bool)
    plates = {}
    up = np.array([0.0, 0.0, 1.0])
    for name, indices in row["plates"].items():
        ids = np.asarray(indices)
        ornament[ids] = True
        faces = tri[np.isin(tri[:, 0], ids)]
        local = rest[ids]
        center = local.mean(axis=0)
        normal = np.linalg.eigh(np.cov(local.T))[1][:, 0]
        if center[:2] @ normal[:2] < 0:
            normal = -normal
        reach = _unit(up - normal * (up @ normal))
        side = _unit(np.cross(reach, normal))
        size = np.max(np.linalg.norm(local - center, axis=1))
        # Joint local axes turn with the original attachment throughout the clip.
        bone = arm.data.bones[name]
        basis = np.array(bone.matrix_local.to_3x3())
        axes = np.stack((normal, reach, side)) @ basis
        lut = np.full(len(rest), -1, dtype=int)
        lut[ids] = np.arange(len(ids))
        plates[name] = (ids, lut[faces].tolist(), axes, size)
    if len(plates) > 24 or len(mesh.vertices) * len(frames) > 24000000:
        stats["clearance_skipped"] = True
        return
    body = tri[~ornament[tri].any(axis=1)]
    cloth = np.zeros(len(rest), bool)
    cloth[[idx for idx, _ in row["old"]["下半身"]]] = True
    anchors = _anchors(rest, tri, cloth & ~ornament, plates, arm)
    stats["hem_anchors"] = len(anchors)
    scene = bpy.context.scene
    ctx = bpy.context
    dg = ctx.evaluated_depsgraph_get()
    solution = {k: np.zeros((len(frames), 3)) for k in plates}
    poses = {k: [] for k in plates}
    cache = []
    blocked = 0
    # Store only the rig-space vertices and orientations needed for exact rechecks.
    for i, t in enumerate(frames):
        if not i % 32:
            progress(0.94 + 0.023 * i / len(frames), f"检查硬饰件与裙布、腿部 · 第 {t} 帧")
        scene.frame_set(t)
        rig = arm.evaluated_get(dg)
        ev = obj.evaluated_get(dg)
        m = np.array(rig.matrix_world.inverted() @ ev.matrix_world)
        points = _read(ev.data.vertices, "co", 3, np.float32) @ m[:3, :3].T + m[:3, 3]
        cache.append(points.astype("f"))
        gain = track.strips[0].influence
        # The location basis is the pre-rotation pose of the joint.
        for name in plates:
            p = rig.pose.bones[name]
            parent = p.parent
            pre = parent.matrix @ parent.bone.matrix_local.inverted() @ p.bone.matrix_local
            poses[name].append((np.array(pre.to_3x3()) * max(0.01, gain), np.array(p.matrix.to_3x3())))

    def check(points, name, i):
        ids, faces, axes, size = plates[name]
        geo = points[ids]
        world = axes @ poses[name][i][1].T
        center = geo.mean(axis=0) + (solution[name][i] @ world) * size
        # Cull distant triangles before constructing a narrow-phase BVH.
        band = np.sum((points - center) ** 2, axis=1) < (size * 2.1) ** 2
        region = body[band[body].any(axis=1)]
        if not len(region):
            return lambda shift: True
        use, remap = np.unique(region, return_inverse=True)
        tree = _tree(points[use], remap.reshape(-1, 3).tolist())
        return lambda shift: not tree.overlap(_tree(geo + (shift @ world) * size, faces))

    for name, motion in solution.items():
        ids, _, axes, size = plates[name]
        rest_basis = np.array(arm.data.bones[name].matrix_local.to_3x3())
        for i, points in enumerate(cache):
            if name in anchors:
                verts, w, offset, _ = anchors[name]
                rot = poses[name][i][1]
                shift = w @ points[verts] - points[ids].mean(axis=0) - rot @ rest_basis.T @ offset
                motion[i] = (axes @ rot.T @ shift) / size
            clear = check(points, name, i)
            if clear(motion[i]):
                continue
            blocked += 1
            initial = motion[i].copy()
            for value in np.arange(0.04, 0.55, 0.04):
                if clear(initial + [-value, 0.0, 0.0]):
                    motion[i] = initial + [-value - 0.01, 0.0, 0.0]
                    break
                if clear(initial + [value, 0.0, 0.0]):
                    motion[i] = initial + [value + 0.01, 0.0, 0.0]
                    break
            else:
                for step in (0.94, 0.84, 0.72, 0.58, 0.43, 0.25, 0.0):
                    if clear(initial * step):
                        motion[i] = initial * step
                        break
    unresolved = 0
    # The largest plate is usually central. Seat neighbours in succession,
    # moving tangentially to preserve their clearance from the cloth.
    settled = []
    pairs = 0
    largest = max(solution, key=lambda n: plates[n][3])
    origin = rest[plates[largest][0]].mean(axis=0)
    for j, name in enumerate(
        sorted(solution, key=lambda n: np.linalg.norm(rest[plates[n][0]].mean(axis=0) - origin))
    ):
        motion = solution[name]
        ids, faces, axes, size = plates[name]
        progress(0.964 + 0.024 * j / len(plates), "平滑硬饰件挂点轨迹并复测")
        for i, points in enumerate(cache):
            if not settled:
                break
            world = axes @ poses[name][i][1].T
            center = points[ids].mean(axis=0) + motion[i] @ world * size
            near = []
            for other in settled:
                separation = center - points[plates[other][0]].mean(axis=0)
                distance = np.linalg.norm(separation)
                if distance < size + plates[other][3]:
                    near.append((distance - plates[other][3], _unit(separation) @ world.T, other))
            if not near:
                continue
            clear = check(points, name, i)
            if clear(motion[i]):
                continue
            pairs += 1
            _, axis, other = min(near, key=lambda z: z[0])
            line = axis @ world
            depth = (
                (np.max(points[plates[other][0]] @ line) - np.min(points[ids] @ line)) / size
                - motion[i] @ axis
                + 0.007
            )
            valid = False
            for k in (0.0, 0.5, 1.0, 1.5, 2.0, -1.0, 3.0):
                direction = axis.copy()
                direction[0] *= 1.0 - k
                if direction @ axis < 0.2 or depth <= 0:
                    continue
                shift = direction * depth / (direction @ axis)
                if np.linalg.norm(shift) < 0.5 and clear(motion[i] + shift):
                    motion[i] += shift
                    valid = True
                    break
            if valid:
                continue
            side = np.array([0.0, 0.0, 1.0 if axis[2] > 0 else -1.0])
            candidates = (
                side,
                axis,
                _unit(np.array([0.0, axis[1], axis[2]])),
                _unit(side + [-0.55, 0.0, 0.0]),
            )
            for step in (0.07, 0.135, 0.21, 0.29, 0.38, 0.47):
                found = next((d for d in candidates if clear(motion[i] + d * step)), None)
                if found is not None:
                    motion[i] += step * found
                    break
            else:
                unresolved += 1
        if inversion is not None and name in anchors:
            # Close the modelled air gap along the original attachment only.
            # Never jump to an unrelated pleat when the skirt turns inside out.
            verts, w, _, cap = anchors[name]
            for i, points in enumerate(cache):
                if inversion[i] <= 1.0e-6:
                    continue
                world = axes @ poses[name][i][1].T
                delta = world @ (w @ points[verts] - points[cap].mean(axis=0)) / size - motion[i]
                d = np.linalg.norm(delta)
                if d < 0.015:
                    continue
                step = delta * (min(0.23, d - 0.01) / d) * inversion[i]
                clear = check(points, name, i)
                if clear(motion[i] + step):
                    motion[i] += step
                elif clear(motion[i]):
                    lo, hi = 0.0, 1.0
                    for _ in range(5):
                        mid = (lo + hi) * 0.5
                        if clear(motion[i] + mid * step):
                            lo = mid
                        else:
                            hi = mid
                    motion[i] += lo * step
        raw = motion.copy()
        pad = np.pad(raw, ((2, 2), (0, 0)), mode="edge")
        smooth = sum(v * pad[i : i + len(raw)] for i, v in enumerate((0.08, 0.22, 0.4, 0.22, 0.08)))
        for i in range(len(raw)):
            if np.max(np.abs(smooth[i] - raw[i])) > 1.0e-6 or np.any(raw[i]):
                clear = check(cache[i], name, i)
                if clear(smooth[i]):
                    motion[i] = smooth[i]
                elif not clear(raw[i]) and clear(np.zeros(3)):
                    motion[i] = 0.0
            axes, size = plates[name][2:]
            pre, rot = poses[name][i]
            shift = rot @ (motion[i] @ axes) * size
            cache[i][ids] += shift
            motion[i] = np.linalg.solve(pre, shift)
        settled.append(name)
        body = np.vstack((body, ids[np.asarray(faces)]))
    _write(track, arm, frames, solution)
    stats["plate_clearance"] = dict(contacts=blocked, neighbours=pairs, unresolved=unresolved)

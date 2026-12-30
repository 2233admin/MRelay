# SPDX-License-Identifier: GPL-3.0-only
"""The settled garment on a body that moves: written out for move_worker.py, and its answer put on screen."""

from __future__ import annotations

import json
import struct

import bpy
import numpy as np

from . import dress, finish, motion

HOW = {
    "substeps": 20,
    "iterations": 25,
    "settle": 0.5,  # seconds the body holds still first: this solver's cloth is not quite the other's
    "air": 1.0,
    "damp": 1e-3,
    "push": 2e3,
    "push damp": 1e-2,
    "friction": 0.3,
    "margin": 0.0015,
    "gap": 0.002,
    "thread": 2e3,
    "pairs": 64,  # contacts kept for one point; Newton drops the rest without a word
}
NEAR = 0.3  # of the body, only what is this near the cloth can touch it, at any time
CACHE = "mrelay_move"
TORN = 1.5  # a triangle pulled this far beyond how it started hangs on something
WEIGH = 0.2  # kg to the square metre of a cloth of density 1, a shirt cotton


def _faces(mesh):
    mesh.calc_loop_triangles()
    out = np.empty(len(mesh.loop_triangles) * 3, "i4")
    mesh.loop_triangles.foreach_get("vertices", out)
    return out.reshape(-1, 3)


def _shown(obj):
    shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = shown.to_mesh()
    points, faces = dress.points_of(mesh, shown.matrix_world), _faces(mesh)
    shown.to_mesh_clear()
    return points, faces


def pack(ctx, pattern, body, start, end, keep, folder, how):
    """Write job.npz. The cloth is taken as it hangs on screen, the body from its own animation."""
    scene = ctx.scene
    pieces = [n for n in pattern.outline if n in bpy.data.objects]
    if missing := sorted(set(pattern.outline) - set(pieces)):
        raise ValueError(f"场景里没有这些板片：{', '.join(missing[:6])}；先打开解算好的文件")
    if end - start < 2:
        raise ValueError("end 要比 start 至少大 2 帧")
    finish.unsealed(pieces)
    objects = {n: bpy.data.objects[n] for n in pieces}
    points = {n: _shown(o)[0] for n, o in objects.items()}
    uv = {n: dress.flat_of(o) for n, o in objects.items()}
    faces = {n: _faces(o.data) for n, o in objects.items()}
    seams = [s[:4] for s in json.loads(scene.get(dress.SEAMS, "[]")) if {s[0], s[2]} <= set(pieces)]
    before, frames = scene.frame_current, []
    scene.frame_set(start)  # the seams are closed round the body as it starts
    for n, moved in finish.drawn(pieces, points).items():
        points[n] = points[n] + moved
    through = [(n, None, f"{n} knot") for n in pieces if f"{n} knot" in pieces]  # a bow is sewn through
    cloth = motion.Cloth(points, uv, faces, seams, [*pattern.tacks, *through])
    if len(cloth.ties):
        wide = np.linalg.norm(np.diff(cloth.points[cloth.ties], axis=1)[:, 0], axis=1).max()
        if wide > 0.02:
            scene.frame_set(before)
            raise ValueError(f"缝还开着 {wide * 1000:.0f} 毫米：时间轴先停在衣服停稳的那一帧")
    try:
        for frame in range(start, end + 1):
            scene.frame_set(frame)
            at, skin_tri = _shown(body)
            if frames and len(at) != len(frames[0]):
                raise ValueError(f"{body.name} 的点数在动画里变了，关掉会改点数的修改器")
            frames.append(at)
    finally:
        scene.frame_set(before)
    frames = np.array(frames)
    low, high = cloth.points.min(0) - NEAR, cloth.points.max(0) + NEAR
    close = ((frames[0] > low) & (frames[0] < high)).all(1)
    if not close[skin_tri].all(1).any():
        raise ValueError(f"第 {start} 帧 {body.name} 离衣服太远：动作要从衣服停稳时的站姿开始")
    turns, places = motion.trunk(frames[:, np.unique(skin_tri[close[skin_tri].all(1)])])
    skin = motion.seen(frames, turns, places)
    close = ((skin > low) & (skin < high)).all(2).any(0)  # also a hand that comes down on the skirt later
    used, skin_tri = np.unique(skin_tri[close[skin_tri].all(1)], return_inverse=True)
    skin, skin_tri = skin[:, used], skin_tri.reshape(-1, 3)
    under = dress.crossings(
        dress._tree(cloth.points, cloth.tri), cloth.tri, dress._tree(frames[0][used], skin_tri)
    )

    of = [pattern.cloths[pattern.info[n]["cloth"]] for n in cloth.names]
    density, young, bend = (np.array([c[k] for c in of], float) for k in ("density", "young", "bend"))
    held = {  # elastic and waistbands: what the solve held to the skin stays on the skin
        int(cloth.to[cloth.first[n] + p])
        for n in pieces
        for edge in pattern.info[n].get("hold", [])
        for p in dress.edge_run(n, edge)
    }
    pins = []
    for p in sorted(held):
        off = np.linalg.norm(frames[0][used] - cloth.points[p], axis=1)
        pins += [(p, q) for q in np.argsort(off)[:3]]
    hinge = motion.hinges(cloth.tri)
    pressed = set()
    for n, o in objects.items():
        if line := o.data.attributes.get("ppf_fold_angle"):
            angle = np.empty(len(line.data), "f4")
            line.data.foreach_get("value", angle)
            ends = np.empty(len(o.data.edges) * 2, "i4")
            o.data.edges.foreach_get("vertices", ends)
            for p, q in cloth.to[ends.reshape(-1, 2)[np.abs(angle) > 1e-3] + cloth.first[n]].tolist():
                pressed.add((min(p, q), max(p, q)))
    folded = np.array([bool(o.get("mrelay_folded")) for o in objects.values()])  # a bow is its folds
    ironed = np.array([(min(p, q), max(p, q)) in pressed for p, q in hinge[:, 2:4].tolist()], bool)
    stiff = np.sqrt(bend[cloth.of[hinge[:, 4]]] * bend[cloth.of[hinge[:, 5]]])
    still = folded[cloth.of[hinge[:, 4]]]
    limp = np.where(ironed, 0.05, np.clip(stiff * 0.012, 5e-4, 0.3))
    limp = np.where(still, 0.5, limp)  # a real bow has interfacing in it
    np.savez(
        folder / "job.npz",
        points=cloth.points, to=cloth.to, first=list(cloth.first.values()), names=cloth.names,
        tri=cloth.tri, poses=cloth.poses, areas=cloth.areas, ties=cloth.ties, tacks=cloth.tacks,
        pins=np.array(pins, int).reshape(-1, 2), density=WEIGH * density[cloth.of],
        stretch=np.clip(density * young, 500, 5e3)[cloth.of],
        hinges=hinge, bend=limp,
        keep=np.where(ironed | still, 1.0, keep),
        start=start, skin=skin, skin_tri=skin_tri, turns=turns, places=places,
        how=json.dumps({**HOW, "fps": scene.render.fps / scene.render.fps_base, **how}),
    )  # fmt: skip
    return {"points": len(cloth.points), "faces": len(cloth.tri), "skin": len(used), "crossing": len(under)}


def show(ctx, pattern, folder, start):
    """Play moved.npz on the pieces, from frame `start` on (None is where it was taken), each from a point
    cache of its own."""
    job, moved = np.load(folder / "job.npz"), np.load(folder / "moved.npz")["points"]
    scene, start = ctx.scene, int(job["start"]) if start is None else start
    pieces = list(pattern.outline)
    objects = {n: bpy.data.objects[n] for n in pieces if n in bpy.data.objects}
    if len(objects) < len(pieces):
        raise ValueError("场景里的板片和这次解算的不一样，先打开当时的文件")
    sizes = [len(o.data.vertices) for o in objects.values()]
    first = job["first"].tolist()
    if list(objects) != job["names"].tolist() or [*np.cumsum([0, *sizes])] != [*first, len(job["to"])]:
        raise ValueError("场景里的板片和这次解算的不一样，先打开当时的文件")
    finish.unsealed(pieces)
    world = motion.back(moved.astype(float), job["turns"], job["places"])
    for obj, frames in zip(objects.values(), motion.split(world, job["to"], first), strict=True):
        n = obj.name
        back = np.array(obj.matrix_world.inverted())
        local = np.einsum("ij,fpj->fpi", back[:3, :3], frames) + back[:3, 3]
        path = folder / f"{bpy.path.clean_name(n)}-{pieces.index(n)}.pc2"
        head = struct.pack("<12siiffi", b"POINTCACHE2\0", 1, local.shape[1], float(start), 1.0, len(local))
        path.write_bytes(head + local.astype("<f4").tobytes())
        for old in [m for m in obj.modifiers if m.type == "MESH_CACHE"]:
            obj.modifiers.remove(old)
        cache = obj.modifiers.new(CACHE, "MESH_CACHE")
        cache.cache_format, cache.filepath, cache.frame_start = "PC2", str(path), float(start)
        obj.modifiers.move(len(obj.modifiers) - 1, 0)
    scene.frame_start, scene.frame_end = start, start + len(world) - 1
    scene.frame_set(start)
    return {**judge(moved, job), "frames": len(world)}


def _inside(tree, point, by=0.0005):
    """Under the skin. The body is cut off some way from the cloth, and seen past that rim any point seems to
    lie behind the surface: only what lies straight under it counts."""
    near, normal, _, far = tree.find_nearest(point)
    deep = -float(np.dot(np.subtract(point, near), normal))
    return deep > max(by, far / 2)


def judge(moved, job):
    """Points of the cloth inside the body, and how far threads are pulled, at the worst of the frames."""
    skin, tri, cut, poses = job["skin"], job["skin_tri"], job["tri"], job["poses"]
    through, stretch, torn = [], [], []

    def pulled(now):
        sides = np.stack([now[cut[:, k]] - now[cut[:, 0]] for k in (1, 2)], axis=2)
        return np.linalg.svd(sides @ poses, compute_uv=False)[:, 0]

    start = np.maximum(pulled(job["points"]), 1)  # what the solve left is not the fault of the motion
    for now, body in zip(moved, skin, strict=True):
        tree = dress._tree(body, tri)
        through.append(sum(_inside(tree, p) for p in now))
        longer = pulled(now) / start
        stretch.append(np.percentile(longer, 99))
        torn.append(int((longer > TORN).sum()))
    return {
        "through": int(max(through)),
        "through_frame": int(np.argmax(through)),
        "through_mean": round(float(np.mean(through)), 1),
        "stretch": round(float(max(stretch)), 3),
        "torn": max(torn),  # triangles, in the worst frame: a snag is small, and 99 % of the cloth hides it
        "torn_frame": int(np.argmax(torn)),
    }

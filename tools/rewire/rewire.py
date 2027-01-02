# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""把一件件重排成匀的方格，合进别处改好的形状和眼睛，再让上面的发片真的压在上面。用法见 README.md。"""

import json
import os
import sys
import time
import types

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src", "mrelay")
for name, folder in (
    ("mrelay", SRC),
    ("mrelay.asset", os.path.join(SRC, "asset")),
):  # without the whole add-on
    module = types.ModuleType(name)
    module.__path__ = [folder]
    sys.modules.setdefault(name, module)

from mrelay.asset import even, lap, tips  # noqa: E402

THIN = 0.008  # 格子小于 8 毫米的是细发丝：照着线插点就够，再去贴面反而起疙瘩


def points(o):
    x = np.empty(len(o.data.vertices) * 3, "f")
    o.data.vertices.foreach_get("co", x)
    return x.reshape(-1, 3).astype(float)


def faces(o):
    return [list(f.vertices) for f in o.data.polygons]


def creases(mesh):
    held = mesh.attributes.get("crease_edge")
    if not held:
        return {}
    hard = {tuple(sorted(e.vertices)): held.data[e.index].value for e in mesh.edges}
    return {e: float(v) for e, v in hard.items() if v > 0}


def borrowed(path, names):
    """另一个文件里这些件的 {名字: (点, 面)}，读完就扔掉。"""
    with bpy.data.libraries.load(path) as (there, here):
        names = [n for n in there.objects if n in names]
        here.objects = list(names)
    out = {}
    for n, o in zip(names, here.objects, strict=True):
        if o.type == "MESH":
            out[n] = points(o), faces(o)
        bpy.data.objects.remove(o)
    return out


def tree(x, f):
    return BVHTree.FromPolygons(x.tolist(), [list(q) for q in f])


def smoothed(x, f, sharp):
    """细分两级以后的点和面。"""
    mesh = bpy.data.meshes.new("t")
    mesh.from_pydata(x.tolist(), [], [list(q) for q in f])
    crease(mesh, sharp)
    o = bpy.data.objects.new("t", mesh)
    bpy.context.scene.collection.objects.link(o)
    o.modifiers.new("s", "SUBSURF").levels = 2
    bpy.context.view_layer.update()
    done = o.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
    out = np.array([v.co for v in done.vertices]), [list(q.vertices) for q in done.polygons]
    bpy.data.objects.remove(o)
    bpy.data.meshes.remove(mesh)
    return out


def crease(mesh, sharp):
    if sharp:
        held = mesh.attributes.new("crease_edge", "FLOAT", "EDGE")
        held.data.foreach_set("value", [sharp.get(tuple(sorted(e.vertices)), 0.0) for e in mesh.edges])


def followed(x, before, after, near):
    """别处把 before 改成了 after，网不一样的 x 跟着最近的几个点走。"""
    if before.shape != after.shape or np.abs(after - before).max() < 1e-6:
        return x
    kd = KDTree(len(before))
    for n, v in enumerate(before):
        kd.insert(v, n)
    kd.balance()
    out = x.copy()
    for n, v in enumerate(x):
        found = kd.find_n(Vector(v), near)
        ids, far = [i for _, i, _ in found], np.array([d for *_, d in found])
        w = np.exp(-((far / far.mean()) ** 2))
        # 挪多少按一次式拟合；只取平均的话，每个老点旁边都会平一小段，细发丝就成了波纹
        side = np.c_[np.ones(near), (before[ids] - v) / far.mean()] * w[:, None]
        hold = np.diag([0, 0.05, 0.05, 0.05]) * w.sum()
        out[n] += np.linalg.solve(side.T @ (side / w[:, None]) + hold, side.T @ (after - before)[ids])[0]
    return out


def homes(x, f, net, old):
    """每个新格子落在哪个老格子上。发片有正反两层，只认朝同一边的。"""
    quads, where = x[f], tree(net, old)
    out = []
    for mid, way in zip(
        quads.mean(1), np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1]), strict=True
    ):
        best = where.find_nearest(Vector(mid))
        if best[1].dot(Vector(way)) < 0:
            same = [h for h in where.find_nearest_range(Vector(mid), 0.02) if h[1].dot(Vector(way)) > 0]
            best = min(same, key=lambda h: h[3], default=best)
        out.append(best[2])
    return np.array(out)


def coordinates(x, f, net, old, home, layers):
    """新格子每个角的贴图坐标：看它在老格子里的什么位置。"""
    out = {k: np.zeros((len(f), 4, 2)) for k in layers}
    for n, (corners, h) in enumerate(zip(x[f], home, strict=True)):
        q = net[old[h]]
        sides = np.stack([q[1] - q[0] + q[2] - q[3], q[3] - q[0] + q[2] - q[1]], 1) / 2
        at = np.linalg.lstsq(sides, (corners - q.mean(0)).T, rcond=None)[0].T + 0.5
        s, t = np.split(at.clip(-0.6, 1.6), 2, 1)
        for k, uv in layers.items():
            a, b, c, d = uv[h]
            out[k][n] = (1 - s) * (1 - t) * a + s * (1 - t) * b + s * t * c + (1 - s) * t * d
    return out


def rewire(o, before, after, size):
    """`before` 是这件原来的形状，`after` 是别处改过以后的；网换成匀的，形状照 after。"""
    mesh, began = o.data, time.time()
    net, old, sharp = points(o), np.array(faces(o)), creases(mesh)
    was = even.read(net, old)
    s = even.sides(net, old)
    wide = (s[:, 0] * s[:, 1]).sum() / (2 * np.linalg.norm(np.ptp(net, 0)))
    size = float(np.clip(wide / 3, 0.004, size))
    on = even.limit(net, old, sharp)
    x, f, hard = even.evened(on, old, size, sharp)
    home = homes(x, f, on, old)
    layers = {u.name: np.array([c.uv for c in u.data]).reshape(-1, 4, 2) for u in mesh.uv_layers}
    layers = coordinates(x, f, on, old, home, layers)
    if size > THIN:
        skin = tree(*before)
        for _ in range(2):
            x = even.laid(x, f, lambda p: np.array([skin.find_nearest(Vector(v))[0] for v in p]))
    x = followed(x, before[0], after[0], 12)
    cage = even.caged(x, f, hard, 40 if size > THIN else 4)
    now = even.read(cage, f)
    new = bpy.data.meshes.new(mesh.name)
    new.from_pydata(cage.tolist(), [], f.tolist())
    for m in mesh.materials:
        new.materials.append(m)
    kind = np.array([p.material_index for p in mesh.polygons], "i")[home]
    new.polygons.foreach_set("material_index", kind)
    new.polygons.foreach_set("use_smooth", [True] * len(f))
    for k, uv in layers.items():
        new.uv_layers.new(name=k).data.foreach_set("uv", uv.astype("f").ravel())
    if mesh.uv_layers.active:
        new.uv_layers.active = new.uv_layers[mesh.uv_layers.active.name]
    crease(new, hard)
    name, o.data = o.name, new
    # 两头都要量：只从新网量到旧网，缩成一根线也是零误差
    done, goal = smoothed(cage, f, hard), after
    lost, more = tree(*done), tree(*goal)
    lost = np.percentile([lost.find_nearest(Vector(v))[3] for v in goal[0]], 95) * 1000
    more = np.percentile([more.find_nearest(Vector(v))[3] for v in done[0]], 95) * 1000
    print(
        f"@ {name} {was['faces']} → {now['faces']} 面，长宽比 {was['middle']:.1f} → {now['middle']:.1f}，"
        f"长条 {was['long']:.0%} → {now['long']:.0%}，少了 {lost:.1f} 多了 {more:.1f} 毫米，"
        f"{'匀' if now['even'] else '还不匀'}，{time.time() - began:.0f} 秒",
        flush=True,
    )


def moved(names, before, after):
    """没重排的件，别处挪过就跟着挪。"""
    for n in names:
        if n in before and n in after:
            o = bpy.data.objects[n]
            x = points(o)
            y = followed(x, before[n][0], after[n][0], 8)
            if y is not x:
                o.data.vertices.foreach_set("co", y.astype("f").ravel())
                print(f"@ 挪 {n} {np.abs(y - x).max() * 1000:.0f} 毫米")


def swapped(path, names):
    """整件换成另一个文件里的。"""
    with bpy.data.libraries.load(path) as (there, here):
        names = [n for n in there.objects if n in names]
        here.objects = list(names)
    for n, o in zip(names, here.objects, strict=True):
        mine = bpy.data.objects[n]
        mine.data, mine.matrix_basis = o.data, o.matrix_basis.copy()
        bpy.data.objects.remove(o)
    print(f"@ 换了 {len(names)} 件")


def repainted(o, out):
    """翻到外面来的发根原来埋着，贴图里烤的是暗处的颜色；朝外而又比平常暗得多的格子，改用旁边好格子的颜色。"""
    mesh = o.data
    layer = mesh.uv_layers.get("织色") or mesh.uv_layers.active
    nodes = [n for m in mesh.materials if m and m.node_tree for n in m.node_tree.nodes]
    images = [n.image for n in nodes if n.type == "TEX_IMAGE" and n.image and n.outputs[0].is_linked]
    images = [i for i in images if i.name != "杏色碎光"]
    if not layer or not images or not out.any():
        return 0
    wide, high = images[0].size
    px = np.empty((high, wide, 4), "f")
    images[0].pixels.foreach_get(px.ravel())
    uv = np.empty(len(layer.data) * 2, "f")
    layer.data.foreach_get("uv", uv)
    uv = uv.reshape(-1, 4, 2)
    at = uv.mean(1)
    spots = np.concatenate([uv, uv.mean(1, keepdims=True)], 1)
    x, y = (spots * (wide, high)).astype(int).clip(0, (wide - 1, high - 1)).transpose(2, 0, 1)
    light = px[y, x, :3].mean(2)
    usual = np.median(light[:, 4])
    dark = out & (light.min(1) < 0.9 * usual)
    good = np.nonzero(out & (light.min(1) >= 0.95 * usual))[0]
    middle = points(o)[np.array(faces(o))].mean(1)
    for n in np.nonzero(dark)[0]:
        uv[n] = at[good[np.linalg.norm(middle[good] - middle[n], axis=1).argmin()]]
    layer.data.foreach_set("uv", uv.ravel())
    return int(dark.sum())


def lapped(top, under):
    """top 整条边都压在 under 外面：根上贴平，越往下离得越开。"""
    low = bpy.data.objects[under].evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = low.to_mesh()
    base = np.array([v.co for v in mesh.vertices])
    skin = tree(base, [list(q.vertices) for q in mesh.polygons])
    middle = np.array([0, np.median(base[:, 1]), base[:, 2].max() - 0.16])
    o = bpy.data.objects[top]
    x, f, sharp = points(o), np.array(faces(o)), creases(o.data)
    on = even.limit(x, f, sharp)
    out = on - middle
    out /= np.linalg.norm(out, axis=1, keepdims=True)

    def height(p):
        high = np.full(len(p), np.nan)
        for n, (v, d) in enumerate(zip(p, out, strict=True)):
            hit = skin.ray_cast(Vector(v + d * 0.05), Vector(-d), 0.08)
            if hit[0]:
                high[n] = hit[3] - 0.05
        return high

    q = on[f]
    flat, way = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1]), np.zeros_like(on)
    for i in range(4):
        np.add.at(way, f[:, i], flat)
    outer = (way * out).sum(1) > 0
    high = height(on)
    was = lap.read(high[outer])
    fall = np.clip((on[:, 2].max() - on[:, 2]) / 0.16, 0, 1)
    gap = 0.0003 + 0.0022 * fall + outer * (0.0003 + 0.001 * fall)
    for _ in range(5):
        x += lap.lift(high, gap, f)[:, None] * out
        on = even.limit(x, f, sharp)
        shell = tree(on, f[outer[f].all(1)])  # 里层不许顶穿外层
        for n in np.nonzero(~outer)[0]:
            hit = shell.ray_cast(Vector(on[n] + out[n] * 0.02), Vector(-out[n]), 0.03)
            if hit[0]:
                x[n] -= out[n] * max(0, hit[3] - 0.02 + 0.0006)
        high = height(even.limit(x, f, sharp))
        high[~outer] = np.nan
    o.data.vertices.foreach_set("co", x.astype("f").ravel())
    o.data.update()
    fixed = repainted(o, outer[f].all(1))
    now = lap.read(height(even.limit(x, f, sharp))[outer])
    print(
        f"@ {top} 压 {under}：埋住 {was['buried']:.0%} → {now['buried']:.0%}，"
        f"原来最深 {was['deep'] * 1000:.0f} 毫米，补色 {fixed} 格"
    )


def check(path, names):
    """这些件匀不匀。有一件不匀就不算过，说清是哪件、差多少。"""
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path), load_ui=False)
    bad = 0
    for o in bpy.context.scene.objects:
        if o.type != "MESH" or o.hide_render or not any(k in o.name for k in names):
            continue
        sides = {len(f) for f in faces(o)}
        now = even.read(points(o), np.array(faces(o))) if sides == {4} else None
        if now is None or not now["even"]:
            bad += 1
            why = f"长宽比 {now['middle']:.1f}，长条占 {now['long']:.0%}" if now else "有不是四边的面"
            rule = f"长宽比要在 {even.PASS['middle']:g} 以内，长条不超过 {even.PASS['long']:.0%}"
            print(f"@ 还不匀 {o.name}：{why}。{rule}")
    print(f"@ {'没过' if bad else '都匀'}，{bad} 件不匀")
    return bad


def check_tips(path, names, least=0.012):
    """宽过 1.2 厘米的发缕，梢要慢慢收窄。有一缕太钝就不算过，说清在哪里。"""
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(path), load_ui=False)
    bad = many = 0
    for o in bpy.context.scene.objects:
        if o.type != "MESH" or o.hide_render or not any(k in o.name for k in names):
            continue
        found = [t for t in tips.read(points(o), np.array(faces(o))) if t["width"] >= least]
        many += len(found)
        for t in tips.blunt(found):
            bad += 1
            where = "、".join(f"{v:.2f}" for v in t["at"])
            wide, slow = t["width"] * 1000, t["slow"]
            print(f"@ 太钝 {o.name} 梢在 ({where})：宽 {wide:.0f} 毫米，只用 {slow:.1f} 倍宽就收完")
    print(f"@ {'没过' if bad else '都收得慢'}，{many} 缕里 {bad} 缕太钝，要用 {tips.SLOW:g} 倍宽以上慢慢收")
    return bad


def main(path):
    with open(path, encoding="utf8") as file:
        plan = json.load(file)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(plan["net"]), load_ui=False)
    shown = [o.name for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    even_ = [n for n in shown if any(k in n for k in plan["even"])]
    before, after = (borrowed(os.path.abspath(plan[k]), shown) for k in ("shape", "changed"))
    for n in even_:
        rewire(bpy.data.objects[n], before[n], after[n], plan.get("size", 0.015))
    moved([n for n in shown if n not in even_], before, after)
    for swap in plan.get("swap", ()):
        swapped(os.path.abspath(swap["from"]), [n for n in shown if any(k in n for k in swap["parts"])])
    for top, under in plan.get("over", ()):
        lapped(top, under)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(plan["out"]), compress=True)


def join(path):
    """几份成品各拿做得最好的那几件，拼成一份，别的都不动。"""
    with open(path, encoding="utf8") as file:
        plan = json.load(file)
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(plan["base"]), load_ui=False)
    shown = [o.name for o in bpy.context.scene.objects if o.type == "MESH" and not o.hide_render]
    for swap in plan["swap"]:
        swapped(os.path.abspath(swap["from"]), [n for n in shown if any(k in n for k in swap["parts"])])
    bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(plan["out"]), compress=True)


if __name__ == "__main__":
    if sys.argv[1] == "join":
        sys.exit(join(sys.argv[2]))
    if sys.argv[1] == "tips":
        sys.exit(bool(check_tips(sys.argv[2], sys.argv[3].split(","))))
    if sys.argv[1] == "check":
        sys.exit(bool(check(sys.argv[2], sys.argv[3].split(","))))
    main(sys.argv[1])

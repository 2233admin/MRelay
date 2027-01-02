# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""把做好的角色倒着拆成“几个大面、加线、弯、成品”的一串形状，给 show.py 拍。

python grow.py 成品.blend 输出目录

用的是成品自己的网：隔一圈抽一圈线，抽三遍，剩下的就是大面；每一级留下的角不动，
中间的点拉平。所以画面里的每个面、每条线都能在成品里找到，不是另画的。
这是按成品倒推的演示，不是当时建模的录像，发出去要照实写。
"""

import json
import os
import struct
import sys
import time

import bpy
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import breadth_first_order, connected_components
from scipy.sparse.linalg import splu

LV, EX = 4, 5  # 几级布线；第一级分几步从根部拉出来


def quads(m):
    n = len(m.polygons)
    k = np.empty(n, "i")
    m.polygons.foreach_get("loop_total", k)
    L = len(m.loops)
    v = np.empty(L, "i")
    e = np.empty(L, "i")
    m.loops.foreach_get("vertex_index", v)
    m.loops.foreach_get("edge_index", e)
    s = np.r_[0, np.cumsum(k)[:-1]]
    return k, v, e, s


def levels(m):
    nv, ne = len(m.vertices), len(m.edges)
    E = np.empty(ne * 2, "i")
    m.edges.foreach_get("vertices", E)
    E = E.reshape(-1, 2)
    k, v, e, s = quads(m)
    face = np.repeat(np.arange(len(k)), k)
    use = np.bincount(e, minlength=ne)
    val = np.bincount(E.ravel(), minlength=nv)
    bad = np.zeros(nv, bool)
    bad[v[k[face] != 4]] = True
    bnd = np.zeros(nv, bool)
    bnd[E[use != 2].ravel()] = True
    # 每个角上相邻的两条边：同一点上不相邻的两条就是一条线的前后
    prev = np.arange(len(v)) - 1
    prev[s] = s + k - 1
    a, b = e, e[prev]
    near = {}
    for x, p, q in zip(v.tolist(), a.tolist(), b.tolist(), strict=False):
        near.setdefault(x, []).append((p, q))
    P = []
    for x, c in near.items():
        if bad[x]:
            continue
        if not bnd[x] and val[x] == 4 and len(c) == 4:
            n = {}
            for p, q in c:
                n.setdefault(p, set()).add(q)
                n.setdefault(q, set()).add(p)
            p = next(iter(n))
            o = [q for q in n if q != p and q not in n[p]]
            if len(o) == 1:
                P.append((p, o[0]))
                P.append(tuple(n[p]))
        elif bnd[x] and len(c) >= 1:
            o = {q for y in c for q in y if use[q] != 2}
            if len(o) == 2 and len(c) > 1:
                P.append(tuple(o))
    P = np.array([p for p in P if len(p) == 2], "i").reshape(-1, 2)
    _, loop = connected_components(coo_matrix((np.ones(len(P)), (P[:, 0], P[:, 1])), (ne, ne)), False)
    nl = loop.max() + 1
    q = s[k == 4]
    A = np.r_[loop[e[q]], loop[e[q + 1]]]
    B = np.r_[loop[e[q + 2]], loop[e[q + 3]]]
    near = [set() for _ in range(nl)]
    for x, y in zip(A.tolist(), B.tolist(), strict=False):
        near[x].add(y)
        near[y].add(x)
    lev = np.zeros(nl, "i")
    keep = np.zeros(nl, bool)
    keep[loop[use != 2]] = True
    size = np.bincount(loop)
    for lv in range(LV - 1, 0, -1):
        gone = set()
        seen = set()
        for r in np.argsort(-size):
            if r in seen:
                continue
            st = [int(r)]
            seen.add(int(r))
            while st:
                x = st.pop(0)
                if (
                    lev[x] == 0
                    and not keep[x]
                    and x not in near[x]
                    and len(near[x]) < 60
                    and not (near[x] & gone)
                ):
                    gone.add(x)
                for y in near[x]:
                    if y not in seen:
                        seen.add(y)
                        st.append(y)
        for x in gone:
            lev[x] = lv
            n = near[x]
            for y in n:
                near[y].discard(x)
            if len(n) < 12:
                for y in n:
                    near[y] |= n - {y}
            near[x] = set()
    return E, use, val, lev[loop], face, e, k


def solve(X, E, fix, n):
    free = np.flatnonzero(~fix)
    if not len(free):
        return lambda C: C.copy()
    idx = -np.ones(n, "i")
    idx[free] = np.arange(len(free))
    i = np.r_[E[:, 0], E[:, 1]]
    j = np.r_[E[:, 1], E[:, 0]]
    w = np.ones(len(i))
    W = coo_matrix((w, (i, j)), (n, n)).tocsr()
    D = np.asarray(W.sum(1)).ravel()
    R = W[free]
    M = splu(
        (diags(D[free] + 1e-7) - R[:, free]).tocsc(),
        permc_spec="MMD_AT_PLUS_A",
        options=dict(SymmetricMode=True),
    )
    rest = np.flatnonzero(fix)
    Q = R[:, rest]

    def f(C):
        Y = C.copy()
        Y[free] = M.solve(Q @ C[rest] + 1e-7 * X[free])
        return Y

    return f


def keys(m, X):
    n = len(X)
    E, _use, val, el, face, le, k = levels(m)
    nc, comp = connected_components(coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (n, n)), False)
    out = [None] * (EX + LV - 1)
    for lv in range(LV - 1):
        KE = E[el <= lv]
        d = np.bincount(KE.ravel(), minlength=n)
        corner = (d > 0) & (d != 2) | (val == 2)
        # 没有角的闭圈，隔几个点钉一个
        on = np.flatnonzero(d > 0)
        g, c = connected_components(coo_matrix((np.ones(len(KE)), (KE[:, 0], KE[:, 1])), (n, n)), False)
        has = np.zeros(g, bool)
        has[c[corner]] = True
        for q in np.unique(c[on][~has[c[on]]]):
            r = np.flatnonzero(c == q)
            o = breadth_first_order(
                coo_matrix((np.ones(len(KE)), (KE[:, 0], KE[:, 1])), (n, n)).tocsr(), r[0], False, False
            )
            corner[o[:: max(1, len(o) // (6 * (lv + 1)))]] = True
        # 整块都没有钉子的，用六个最远点
        ok = np.zeros(nc, bool)
        ok[comp[corner]] = True
        for q in np.flatnonzero(~ok):
            r = np.flatnonzero(comp == q)
            corner[r[np.r_[X[r].argmax(0), X[r].argmin(0)]]] = True
        path = solve(X, KE, corner | (d == 0), n)
        fill = solve(X, E, corner | (d > 0), n)

        def sh(C, path=path, fill=fill):
            return fill(path(C))

        if lv == 0:
            # 从最高的角开始，顺着大线一层层长出来
            r = np.flatnonzero(corner)
            coo_matrix((np.ones(len(E)), (E[:, 0], E[:, 1])), (n, n)).tocsr()
            o = np.lexsort((-X[:, 2], comp))
            tops = o[np.r_[np.flatnonzero(np.diff(comp[o]) != 0), n - 1]]
            W = coo_matrix(
                (np.r_[np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) + 1e-6] * 1.0, (E[:, 0], E[:, 1])),
                (n, n),
            ).tocsr()
            from scipy.sparse.csgraph import dijkstra

            dist, pre, _ = dijkstra(W, False, tops, True, min_only=True)
            far = np.zeros(nc)
            np.maximum.at(far, comp, np.where(np.isfinite(dist), dist, 0))
            g = dist / np.maximum(far[comp], 1e-9)
            r.copy()
            [X.copy()]
            for s in range(EX - 1, 0, -1):
                C = X.copy()
                a = r.copy()
                lim = (s - 0.35) / EX
                for _ in range(4000):
                    b = (g[a] > lim) & (pre[a] >= 0)
                    if not b.any():
                        break
                    a[b] = pre[a[b]]
                C[r] = X[a]
                out[s - 1] = sh(C)
            out[EX - 1] = sh(X.copy())
        else:
            out[EX - 1 + lv] = sh(X.copy())
    out[EX + LV - 2] = X
    o = np.argsort(le, kind="stable")
    L = le[o]
    f = face[o]
    p = np.flatnonzero((L[1:] == L[:-1]) & (el[L[1:]] > 0))
    _, patch = connected_components(coo_matrix((np.ones(len(p)), (f[p], f[p + 1])), (len(k), len(k))), False)
    return out, E, el, patch, np.bincount(el, minlength=LV)


KIND = {
    "skin": 1,
    "Doll.Head": 1,
    "face": 8,
    "white-eye": 9,
    "mouth": 10,
    "ink": 11,
    "hair": 3,
    "honey": 3,
    "rust": 3,
    "dark": 3,
    "glaze": 3,
    "black": 4,
    "char": 4,
    "shade": 4,
    "heel": 4,
    "gold": 5,
    "ochre": 5,
    "light": 5,
    "amber": 5,
    "copper": 5,
    "lace": 5,
    "thread": 6,
    "rose": 6,
    "peach": 6,
    "brocade": 6,
    "sun": 7,
    "fire": 7,
}  # 材质名（或材质上的“色号”）→ 怎么上阴影；不认识的当布料


def srgb(c):
    c = np.clip(np.asarray(c, float), 0, None)
    return 255 * np.where(c > 0.0031308, 1.055 * c ** (1 / 2.4) - 0.055, 12.92 * c)


def painted(m, glow, mat):
    """贴图：有几张、每张的像素、每个三角用哪张、每个角在图上哪里。没有贴图的件只写一个 0。"""
    of = {}
    for n, d in enumerate(m.materials):
        for node in d.node_tree.nodes if d and d.node_tree else ():
            if node.type == "TEX_IMAGE" and node.image and node.image != glow and node.outputs[0].is_linked:
                of[n] = node.image
    layer = m.uv_layers.get("织色") or m.uv_layers.active
    images = list(dict.fromkeys(of.values())) if layer else []
    out = [struct.pack("<i", len(images))]
    for image in images:
        wide, high = image.size
        px = np.empty((high, wide, 4), "f")
        image.pixels.foreach_get(px.ravel())
        rgb = srgb(px[:, :, :3]) if image.is_float else 255 * px[:, :, :3]
        out.append(struct.pack("<ii", wide, high) + np.rint(rgb.clip(0, 255)).astype("u1").tobytes())
    if images:
        which = np.array([images.index(of[n]) + 1 if n in of else 0 for n in range(len(m.materials))], "i")
        corner, at = np.empty(len(mat) * 3, "i"), np.empty(len(layer.data) * 2, "f")
        m.loop_triangles.foreach_get("loops", corner)
        layer.data.foreach_get("uv", at)
        out += [which[mat].tobytes(), at.reshape(-1, 2)[corner].tobytes()]
    return b"".join(out)


def main(src, dst, size=None, back=0, floor=731):
    """size、back、floor：一米画多大、转轴往后多少、地面在哪；对原画时才要写，不写就按身高算。"""
    began = time.time()
    os.makedirs(dst, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=src, load_ui=False)
    graph = bpy.context.evaluated_depsgraph_get()
    things = [
        o
        for o in bpy.context.scene.objects
        if o.type == "MESH" and not o.hide_render and len(o.evaluated_get(graph).data.polygons)
    ]
    world = {}
    for o in things:
        m, w = o.evaluated_get(graph).data, np.array(o.matrix_world)
        x = np.empty(len(m.vertices) * 3, "f")
        m.vertices.foreach_get("co", x)
        world[o.name] = x.reshape(-1, 3).astype(float) @ w[:3, :3].T + w[:3, 3]
    low = min(x[:, 2].min() for x in world.values())
    if size is None:
        size = 723 / (max(x[:, 2].max() for x in world.values()) - low)
        floor += size * low
    table = []
    with open(dst + "/geo.bin", "wb") as geo, open(dst + "/grow.bin", "wb") as grow:
        glow = bpy.data.images.get("杏色碎光")
        gw, gh = glow.size if glow else (1, 1)
        px = np.zeros((gh, gw, 4), "f")
        if glow:
            glow.pixels.foreach_get(px.ravel())
        geo.write(struct.pack("ii", gw, gh) + px[:, :, 0].tobytes())
        grow.write(struct.pack("ii", EX + LV - 1, EX))
        for o in things:
            m, w = o.evaluated_get(graph).data, np.array(o.matrix_world)
            m.calc_loop_triangles()
            n, k = len(m.vertices), len(m.loop_triangles)
            x = world[o.name] * [size, size, -size] + [0, back, floor]
            nor = np.empty(n * 3, "f")
            m.vertices.foreach_get("normal", nor)
            nor = nor.reshape(-1, 3) @ w[:3, :3].T * [1, 1, -1]
            col = np.zeros((n, 4), "f")
            attr = m.color_attributes.get("Apricot")
            if attr and attr.domain == "POINT":
                attr.data.foreach_get("color", col.ravel())
                col[:, :3] = srgb(col[:, :3])
            t, mat, pi = np.empty(k * 3, "i"), np.empty(k, "i"), np.empty(k, "i")
            m.loop_triangles.foreach_get("vertices", t)
            m.loop_triangles.foreach_get("material_index", mat)
            m.loop_triangles.foreach_get("polygon_index", pi)
            t, info = t.reshape(-1, 3).astype("i8"), []
            for d in m.materials:
                c = str(d.get("色号", d.name)) if d else ""
                kind = KIND.get(c, 1 if c.startswith("Doll.Head") else 2)
                info.append(
                    [*np.clip(np.round(srgb(d.diffuse_color[:3] if d else (0.8, 0.8, 0.8))), 0, 255), kind]
                )
            info = np.array(info or [[204, 204, 204, 2]], "i")[np.minimum(mat, max(len(info) - 1, 0))]
            uv, flat = m.uv_layers.get("发面"), np.zeros(k * 6, "f")
            if uv:
                i, c = np.empty(k * 3, "i"), np.empty(len(uv.data) * 2, "f")
                m.loop_triangles.foreach_get("loops", i)
                uv.data.foreach_get("uv", c)
                flat = c.reshape(-1, 2)[i].ravel()
            name = o.name.encode("utf8")
            geo.write(struct.pack("iii", n, k, len(name)) + name)
            geo.write(np.column_stack([x, nor, col[:, :3]]).astype("f").tobytes())
            geo.write(np.column_stack([t, info]).astype("i").tobytes() + flat.tobytes())
            geo.write(painted(m, glow, mat))
            shapes, E, el, patch, count = keys(m, x)
            e = np.sort(E, 1).astype("i8")
            code = e[:, 0] * n + e[:, 1]
            q = np.argsort(code)
            code, lab = code[q], np.full((k, 3), 255, "u1")
            for i in range(3):
                p = np.sort(t[:, [i, (i + 1) % 3]], 1)
                z = p[:, 0] * n + p[:, 1]
                j = np.minimum(np.searchsorted(code, z), len(code) - 1)
                hit = code[j] == z
                lab[hit, i] = el[q[j[hit]]]
            own, mid, pc = patch[pi], x[t].mean(1), np.zeros((patch.max() + 1, 3))
            for a in range(3):
                pc[:, a] = np.bincount(own, mid[:, a], len(pc)) / np.maximum(
                    np.bincount(own, minlength=len(pc)), 1
                )
            grow.write(
                struct.pack("ii", n, k)
                + np.array(shapes, "f").tobytes()
                + lab.tobytes()
                + pc[own].astype("f").tobytes()
            )
            sides = np.array([len(f.vertices) for f in m.polygons])
            table.append(
                dict(
                    name=o.name,
                    low=x.min(0).round(1).tolist(),
                    high=x.max(0).round(1).tolist(),
                    faces=len(sides),
                    tris=int((sides == 3).sum()),
                    lines=count.tolist(),
                )
            )
    with open(dst + "/names.json", "w", encoding="utf8") as f:
        json.dump(table, f, ensure_ascii=False)
    faces, tris = sum(r["faces"] for r in table), sum(r["tris"] for r in table)
    print(f"@ {len(table)} 件，{faces} 面，三角面 {tris / faces:.0%}，{time.time() - began:.0f} 秒")


if __name__ == "__main__":
    main(*sys.argv[1:3])

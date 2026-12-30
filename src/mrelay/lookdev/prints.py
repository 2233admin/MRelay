# SPDX-License-Identifier: GPL-3.0-only
"""Wet footprints: what a wet foot leaves on dry, level ground, and how it dries.

The feet are followed through the frames once. Where cloth or skin comes down on the ground, some of its water
goes over: the wetter it is and the longer it stands, the more, and the foot has that much less for the next
step. So the prints get paler from step to step by themselves. A film of water dries at the same speed
everywhere, which is why a print goes from its thin rim inwards. Kept is only when each place gets wet and how
wet, so the frames can be shown in any order.

What the water does then depends on the ground. On varnish or glaze a thin film is not stable: it draws
together into pools and beads (dewetting, here by the Cahn-Hilliard equation, whose blobs grow out of small
differences by themselves). Stone and concrete drink it: it creeps on through pores that are wide in one place
and narrow in another (the porous medium equation), and what one sees is mostly the darkening that Jensen,
Legakis and Dorsey describe in "Rendering of Wet Materials" (1999). The prints lie on the ground as a thin
sheet of their own; the ground and its material stay as they are.
"""

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

from ..core.ops import REGISTRY, Operation, Param, Result
from . import coat, melt, real_size, snow_field, stocking, thick, toon_nodes, toon_ops
from . import stuff as goo

MARK, GROUP, VERSION = "mrelay_wet_prints", "MRelay 湿脚印", 4
WATER = "水"
FLOORS = ("光滑", "吸水")
FILM = "mrelay_print"  # how much water stands there now; 1 is a full print
TAKES = 0.15  # seconds until the ground has most of what it can get
LONG_AGO = -1e5  # frames
TIMES = 4  # a place can be trodden wet so often; each time is kept by itself
LAYERS = 8  # so many prints can lie in one another, the drops being one of them
ENDS = ("", *(str(k) for k in range(1, LAYERS)))
PAUSE = 3  # frames without contact, after which it counts as another time
HOLDS = 2.5  # a soaked sole has water for so many full prints


def _pieces(ties, count):
    """A number for each piece of what is tied together; ties: rows of what hangs on each other."""
    mark = np.arange(count)
    while len(ties):
        least = mark[ties].min(axis=1)
        new = mark.copy()
        for k in range(ties.shape[1]):
            np.minimum.at(new, ties[:, k], least)
        new = new[new]
        if np.array_equal(new, mark):
            break
        mark = new
    return mark


class Sole:
    """What comes down on the ground: a stocking on a leg, or the thing itself."""

    def __init__(self, obj, sock, mm, wet):
        self.obj = obj
        mesh = (sock or obj).data
        if sock:
            count = len(mesh.vertices)
            self.corners = np.empty((3, count), dtype=np.int32)
            self.weights = np.empty((3, count), dtype=np.float32)
            self.lift = np.empty(count, dtype=np.float32)
            for k in range(3):
                mesh.attributes[f"v{k}"].data.foreach_get("value", self.corners[k])
                mesh.attributes[f"w{k}"].data.foreach_get("value", self.weights[k])
            mesh.attributes["lift"].data.foreach_get("value", self.lift)
            mesh.calc_loop_triangles()
            tris = np.empty(3 * len(mesh.loop_triangles), dtype=np.int64)
            mesh.loop_triangles.foreach_get("vertices", tris)
            self.tris = tris.reshape(-1, 3)
        else:
            self.corners, self.tris = None, None
        self.when = None
        if sock and (ends := melt.held(sock).values()):
            self.when = np.empty((len(ends), 3, len(mesh.vertices)), dtype=np.float32)
            for row, end in zip(self.when, ends, strict=True):
                for k, name in enumerate(("damp_from", "damp_till", "damp_most")):
                    mesh.attributes[name + end].data.foreach_get("value", row[k])
        self.off = coat._off(sock) if sock else np.inf  # from then on the foot is bare
        self.wet, self.lost, self.size, self.foot = wet, None, None, None

    def shape(self, deps):
        points, tris = snow_field._shape(self.obj, deps)
        if self.corners is not None:
            points = np.einsum("kn,knj->nj", self.weights, points[self.corners])
            points[:, 2] -= self.lift
            tris = self.tris
        if self.lost is None:
            self.lost = np.zeros(len(points))
            a, b, c = (points[tris[:, k]] for k in range(3))
            area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 6
            self.size = np.maximum(sum(np.bincount(tris[:, k], area, len(points)) for k in range(3)), 1e-12)
        elif len(self.lost) != len(points):
            raise ValueError(f"{self.obj.name} 的点数会变，算不了脚印")
        return points, tris

    def feet(self, points, tris):
        """Which foot each point is on: a number for each piece that hangs together."""
        if self.foot is None:
            self.foot = _pieces(tris, len(points))
        return self.foot

    def water(self, frame):
        if self.when is None or frame >= self.off:  # the water went away with the stocking
            has = np.full(len(self.lost), self.wet)
        else:
            begin, till, most = self.when.swapaxes(0, 1)
            x = np.clip((frame - begin) / np.maximum(till - begin, 1e-3), 0, 1)
            has = np.maximum((most * x * x * (3 - 2 * x)).max(axis=0), self.wet)
        return np.maximum(has - self.lost, 0)


class Ground:
    def __init__(self, low, high, cell, level):
        # Its cells lie on one grid that has no end, so a larger ground has the same ones.
        self.base = np.floor(np.array(low) / cell + 1e-6).astype(int)
        self.low, self.cell, self.level = self.base * cell, cell, level
        self.count = np.maximum(np.ceil(np.array(high) / cell).astype(int) - self.base + 1, 4)
        if (many := float(np.prod(self.count.astype(float)))) > 3e6:
            raise ValueError(f"地面要 {many / 1e4:.0f} 万格，太多：把 fine 调大")
        shape = tuple(self.count[::-1])
        self.free = np.ones(shape, dtype=bool)
        # For each time a place is trodden: all that stands there after it, and when it comes.
        self.film = np.zeros((TIMES, *shape))
        self.first, self.last = np.full((TIMES, *shape), 1e9), np.full((TIMES, *shape), 1e9)
        self.time = np.zeros(shape, dtype=int)

    def cover(self, tree):
        """No prints where something, such as snow, already lies on the ground."""
        for y, x in np.ndindex(self.free.shape):
            at = (self.base + np.array([x, y])) * self.cell
            hit = tree.ray_cast(Vector((*at, self.level + 1e4 * self.cell)), Vector((0, 0, -1)))[0]
            self.free[y, x] &= hit is None or hit.z <= self.level + 0.1 * self.cell

    def tread(self, points, tris, has, soft, share, frame):
        """One moment of contact. Gives back how much film each point of the sole gave, times its area."""
        gone = np.zeros(len(points))
        z = points[:, 2] - self.level
        near = np.flatnonzero(z[tris].min(axis=1) < soft)
        if not len(near):
            return gone
        some = tris[near]
        # Only the cells about the corners that are near are looked at, and those inside large triangles.
        at = np.rint((points[np.unique(some)][:, :2] - self.low) / self.cell).astype(int)
        seen = np.zeros_like(self.free)
        wide = 2
        for dy in range(-wide, wide + 1):
            for dx in range(-wide, wide + 1):
                x, y = at[:, 0] + dx, at[:, 1] + dy
                ok = (x >= 0) & (y >= 0) & (x < self.count[0]) & (y < self.count[1])
                seen[y[ok], x[ok]] = True
        flat = (points[some][:, :, :2] - self.low) / self.cell
        a = np.maximum(np.floor(flat.min(axis=1)).astype(int), 0)
        b = np.minimum(np.ceil(flat.max(axis=1)).astype(int), self.count - 1)
        for (x0, y0), (x1, y1) in zip(a, b, strict=True):
            if max(x1 - x0, y1 - y0) > 2 * wide:
                seen[y0 : y1 + 1, x0 : x1 + 1] = True
        tree = snow_field._tree(points, some)
        up, below = Vector((0, 0, 1)), self.level - 1e3 * soft
        cells, corners, press = [], [], []
        for y, x in np.argwhere(seen & self.free).tolist():
            spot = ((self.base[0] + x) * self.cell, (self.base[1] + y) * self.cell)
            hit, _, tri, _ = tree.ray_cast(Vector((*spot, below)), up)
            if hit is not None and (gap := hit.z - self.level) < soft:
                cells.append((y, x))
                corners.append(some[tri])
                press.append(min(2.5 * (1 - gap / soft), 1.0))  # flesh gives way: the edge presses less
        if not cells:
            return gone
        (y, x), corners = np.array(cells).T, np.array(corners)
        time = self.time[y, x]
        there, last = self.film[time, y, x], self.last[time, y, x]
        want = np.maximum(has[corners].mean(axis=1) * np.array(press) - there, 0)
        # What comes later must not change how the place looked before: it is another time, if worth it.
        anew = (last < 1e8) & (frame - last > PAUSE)
        some = (share * want > 1e-5) & (~anew | ((want > 0.02) & (time < TIMES - 1)))
        y, x, corners, flow, there = y[some], x[some], corners[some], share * want[some], there[some]
        time = time[some] + anew[some]
        self.time[y, x] = time
        self.film[time, y, x] = there + flow
        self.first[time, y, x] = np.minimum(self.first[time, y, x], frame - 1)
        self.last[time, y, x] = frame
        for k in range(3):
            gone += np.bincount(corners[:, k], flow * self.cell**2 / 3, len(points))
        return gone

    def prints(self, margin):
        """[(layer, (row, column), film, first, last)]: each print by itself, with so many cells round it.

        The windows of one layer do not meet. They may reach beyond this ground.
        """
        near = 2 * margin
        k, y, x = np.nonzero(self.film > 1e-5)
        first, last, count = self.first[k, y, x], self.last[k, y, x], len(k)
        ids = np.full(self.film.shape, -1)
        ids[k, y, x] = np.arange(count)
        ties = [np.empty((0, 2), int)]
        used = np.unique(k).tolist()
        for a in used:
            for b in used:
                for one, other in (
                    (ids[a, 1:], ids[b, :-1]),
                    (ids[a, :, 1:], ids[b, :, :-1]),
                ):
                    both = (one >= 0) & (other >= 0)
                    one, other = one[both], other[both]
                    # Side by side and trodden together: the same step.
                    same = np.maximum(first[one], first[other]) <= np.minimum(last[one], last[other]) + PAUSE
                    ties.append(np.stack([one[same], other[same]], axis=1))
        mark = _pieces(np.concatenate(ties), count)
        while True:
            _, mark = np.unique(mark, return_inverse=True)
            many = mark.max(initial=-1) + 1
            begins, box = np.full(many, 1e9), np.full((4, many), 1e9)
            np.minimum.at(begins, mark, first)
            for side, value in zip(box, (y, x, -y, -x), strict=True):
                np.minimum.at(side, mark, value)
            top, left, bottom, right = box[0], box[1], -box[2], -box[3]

            def close(n, top=top, left=left, bottom=bottom, right=right):
                return (
                    (top <= bottom[n] + near)
                    & (bottom >= top[n] - near)
                    & (left <= right[n] + near)
                    & (right >= left[n] - near)
                )

            # The toes and the ball of a foot that come down together are one print too.
            ties = [
                (n, m)
                for n in range(many)
                for m in np.flatnonzero(close(n) & (np.abs(begins - begins[n]) <= PAUSE)).tolist()
                if m > n
            ]
            if not ties:
                break
            mark = _pieces(np.array(ties), many)[mark]
        layer = np.full(many, -1)
        for n in np.argsort(begins, kind="stable").tolist():
            taken = set(layer[close(n)].tolist())
            layer[n] = next((c for c in range(LAYERS - 1) if c not in taken), LAYERS - 2)
        out = []
        for n in np.argsort(begins, kind="stable").tolist():
            its = mark == n
            row, col = int(top[n]) - margin, int(left[n]) - margin
            shape = int(bottom[n]) + margin + 1 - row, int(right[n]) + margin + 1 - col
            film, begin, till = np.zeros(shape), np.full(shape, 1e9), np.full(shape, -1e9)
            at = y[its] - row, x[its] - col
            np.maximum.at(film, at, self.film[k, y, x][its])
            np.minimum.at(begin, at, first[its])
            np.maximum.at(till, at, last[its])
            out.append((int(layer[n]), (row, col), film, begin, till))
        return out


def _chance(seed, rows, cols):
    """A number between -1 and 1 for each place of a grid without end, always the same one there."""
    out = np.full((len(rows), len(cols)), seed, dtype=np.uint64)
    for ids in (rows[:, None], cols[None]):  # splitmix64
        out = (out ^ ids.astype(np.int64).astype(np.uint64)) + np.uint64(0x9E3779B97F4A7C15)
        out = (out ^ (out >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        out = (out ^ (out >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        out ^= out >> np.uint64(31)
    return out / 2.0**63 - 1


def _noise(seed, shape, wide, start=(0, 0)):
    """Smooth noise between -1 and 1 with features about so many cells wide, and finer ones on top.

    start: the row and column of its first cell on the whole ground, so that parts of it fit together.
    """
    out, share, whole = np.zeros(shape), 1.0, 0.0
    while wide >= 1.5:
        ats = [(np.arange(n) + begin) / wide for n, begin in zip(shape, start, strict=True)]
        low = [int(np.floor(at[0])) for at in ats]
        grid = _chance(
            seed, *(np.arange(a, int(np.floor(at[-1])) + 2) for a, at in zip(low, ats, strict=True))
        )
        for axis, at in enumerate(ats):
            k = np.floor(at).astype(int)
            t = at - k
            t = (t * t * (3 - 2 * t)).reshape([-1 if a == axis else 1 for a in (0, 1)])
            k -= low[axis]
            grid = np.take(grid, k, axis) * (1 - t) + np.take(grid, k + 1, axis) * t
        out += share * grid
        whole += share
        share, wide, seed = share * 0.55, wide / 2.1, seed + 101
    return out / max(whole, 1e-9) * 1.6


def gather(film, cell, blob=8.0, long=80.0):
    """A film on smooth ground, cell in mm: draws together into pools and beads about blob mm apart.

    No water is lost. A film that is thick enough stays whole, a thin one breaks up.
    """
    room = max(int(12 / cell), 4)
    c = np.pad(film, room)
    size = c.shape
    ky = 2 * np.pi * np.fft.fftfreq(size[0], cell)[:, None]
    kx = 2 * np.pi * np.fft.rfftfreq(size[1], cell)[None]
    k2 = kx**2 + ky**2
    edge = blob / 17.8  # so that this distance grows fastest
    steps, stiff = 40, 0.5
    dt = long / steps
    under = 1 + dt * k2 * (stiff + edge**2 * k2)
    for _ in range(steps):
        pull = c * (c - 0.5) * (c - 1) - stiff * c
        c = np.fft.irfft2((np.fft.rfft2(c) - dt * k2 * np.fft.rfft2(pull)) / under, size)
    c = np.maximum(c[room:-room, room:-room], 0)
    return c * film.sum() / max(c.sum(), 1e-9)


def drink(film, cell, pores, long=9.0):
    """A film on ground that drinks: creeps on, faster where the pores (0 to 1) are wide."""
    c, steps = film.copy(), max(int(np.ceil(long / (0.2 * cell**2))), 1)
    dt = long / steps / cell**2
    for _ in range(steps):
        for axis in (0, 1):
            a, b = (np.take(c, range(k, c.shape[axis] - 1 + k), axis) for k in (0, 1))
            p, q = (np.take(pores, range(k, c.shape[axis] - 1 + k), axis) for k in (0, 1))
            flow = dt * np.minimum(p, q) * (a**2 - b**2) / 2
            room = [(0, 1) if n == axis else (0, 0) for n in (0, 1)]
            back = [(1, 0) if n == axis else (0, 0) for n in (0, 1)]
            c += np.pad(flow, back) - np.pad(flow, room)
    return c


class Drops:
    """What drips from a foot in the air, what splashes when it lands: (frame, x, y, radius in mm)."""

    def __init__(self, dice, much, mm, fps):
        self.dice, self.much, self.mm, self.fps = dice, much, mm, fps
        self.rows, self.high = [], {}

    def watch(self, key, points, has, soft, level, frame):
        z = points[:, 2] - level
        k = int(np.argmin(z))
        low, was = z[k], self.high.get(key, 0.0)
        wet = float(has[z < low + 4 * self.mm].mean())
        self.high[key] = low
        if low > soft:
            many = self.dice.poisson(self.much * 7.0 * wet / self.fps)
            fall = np.sqrt(2 * low / (9810 * self.mm)) * self.fps
            for _ in range(many):
                x, y = points[k, :2] + self.dice.normal(0, 14 * self.mm, 2)
                self.rows.append((frame + fall, x, y, min(1.3 * np.exp(self.dice.normal(0.25, 0.45)), 5.0)))
        elif was > soft:
            near = points[z < low + soft]
            for _ in range(self.dice.poisson(self.much * 9.0 * wet)):
                out = self.dice.normal(0, 1, 2)
                out *= self.mm * self.dice.uniform(4, 45) / max(np.linalg.norm(out), 1e-9)
                x, y = near[self.dice.integers(len(near)), :2] + out
                self.rows.append((frame + 1, x, y, min(0.7 * np.exp(self.dice.normal(0, 0.4)), 2.5)))

    def stamp(self, film, first, last, free, low, cell):
        """Puts them into the film, a later one round what is there; cell is in the units of the scene."""
        ny, nx = film.shape
        dice = np.random.default_rng(0)  # not the one that later drops have drawn from
        for frame, x, y, size in sorted(self.rows):
            size = max(size * self.mm / cell, 0.8)
            u, v = (x - low[0]) / cell, (y - low[1]) / cell
            wide = int(np.ceil(1.4 * size)) + 1
            bow = dice.uniform(-0.12, 0.12, 2)
            a, b = int(u) - wide, int(v) - wide
            if a < 0 or b < 0 or a + 2 * wide >= nx or b + 2 * wide >= ny or not free[int(v), int(u)]:
                continue
            here = np.s_[b : b + 2 * wide + 1, a : a + 2 * wide + 1]
            yy, xx = np.mgrid[here]
            turn = np.arctan2(yy - v, xx - u)
            r = np.hypot(xx - u, yy - v) / size / (1 + bow[0] * np.sin(2 * turn) + bow[1] * np.cos(3 * turn))
            new = np.sqrt(np.clip(1.25 - r**2, 0, 1)) * (r < 1.12) * free[here]
            fresh = (new > 0.01) & (film[here] < 0.02)
            first[here] = np.where(fresh, frame, first[here])
            last[here] = np.where(fresh, frame + 1, last[here])
            film[here] = np.where(fresh, new, film[here])


def group():
    """How much of each print is there at the frame of the scene."""
    tree, new = toon_nodes._group(GROUP, "GeometryNodeTree", VERSION)
    if not new:
        return tree
    socket = toon_nodes._socket
    socket(tree, "Geometry", "NodeSocketGeometry")
    socket(tree, "几帧干", "NodeSocketFloat", default=1440.0, low=0.001, high=1e9)
    for name in ("厚", "少于就没有"):
        socket(tree, name, "NodeSocketFloat", default=0.0, low=0.0, high=1e6)
    socket(tree, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(tree)
    i, m = t.node("NodeGroupInput").outputs, t.math

    def own(name):
        return t.node("GeometryNodeInputNamedAttribute", {0: name}, data_type="FLOAT").outputs[0]

    frame = t.node("GeometryNodeInputSceneTime").outputs["Frame"]
    much = 0.0
    for end in ENDS:
        now = m("MULTIPLY", own("most" + end), t.step(frame, own("from" + end), own("till" + end)))
        age = m("MAXIMUM", m("SUBTRACT", frame, own("till" + end)), 0.0)
        much = m("MAXIMUM", much, m("SUBTRACT", now, m("DIVIDE", age, i["几帧干"])))
    given = {"Geometry": i["Geometry"], "Name": FILM, "Value": much}
    body = t.node("GeometryNodeStoreNamedAttribute", given, domain="POINT").outputs[0]
    # What is thick has a height and ends somewhere; water is only a film.
    gone = m("LESS_THAN", own(FILM), i["少于就没有"])
    body = t.node(
        "GeometryNodeDeleteGeometry", {"Geometry": body, "Selection": gone}, domain="POINT"
    ).outputs[0]
    high = m("SQRT", m("MAXIMUM", m("SUBTRACT", own(FILM), i["少于就没有"]), 0.0))
    up = t.node("ShaderNodeCombineXYZ", {2: m("MULTIPLY", high, i["厚"])}).outputs[0]
    body = t.node("GeometryNodeSetPosition", {"Geometry": body, "Offset": up}).outputs[0]
    t.node("NodeGroupOutput", {0: body})
    return tree


def material(mm, dark, floor):
    """Water over whatever lies below: lets it through darker, and shines."""
    mat = bpy.data.materials.new("湿脚印")
    mat.node_tree.nodes.clear()
    t = toon_nodes._Tree(mat.node_tree)
    m = t.math
    much = t.node("ShaderNodeAttribute", attribute_name=FILM).outputs["Factor"]
    at = t.vec("SCALE", t.node("ShaderNodeTexCoord").outputs["Object"], 1 / mm)
    smooth = floor == FLOORS[0]
    if smooth:  # water has an edge there
        there = t.step(much, 0.1, 0.2)
        soaked = m("MULTIPLY", there, m("MULTIPLY_ADD", t.step(much, 0.1, 0.8), 0.45, 0.55))
        damp = m("MULTIPLY", t.step(much, 0.01, 0.12), 0.22)  # between the beads the ground is not quite dry
        soaked = m("MAXIMUM", soaked, damp)
    else:  # every grain drinks for itself
        grain = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.7, "Detail": 5.0}).outputs["Factor"]
        soaked = m(
            "MULTIPLY_ADD", m("SUBTRACT", grain, 0.5), m("MULTIPLY", t.step(much, 0.0, 0.2), 0.55), much
        )
        soaked = t.step(soaked, 0.03, 0.62)
        there = m("MULTIPLY", t.step(m("MULTIPLY_ADD", grain, 0.5, much), 0.72, 1.1), 0.55)
    through = t.mix(soaked, (1, 1, 1, 1), (*(1 - dark * k for k in (0.92, 0.97, 1.0)), 1))
    wave = t.node("ShaderNodeTexNoise", {"Vector": at, "Scale": 0.09, "Detail": 2.0}).outputs["Factor"]
    high = m("MULTIPLY_ADD", m("SQRT", much), 1.0 if smooth else 0.3, m("MULTIPLY", wave, 0.35))
    bump = t.node("ShaderNodeBump", {"Height": high, "Distance": 0.45 * mm}).outputs[0]
    film = m("MULTIPLY", t.node("ShaderNodeFresnel", {"IOR": 1.33, "Normal": bump}).outputs[0], there)
    shine = t.node(
        "ShaderNodeBsdfAnisotropic", {"Roughness": 0.05 if smooth else 0.3, "Normal": bump}
    ).outputs[0]
    clear = t.node("ShaderNodeBsdfTransparent", {0: through}).outputs[0]
    t.node(
        "ShaderNodeOutputMaterial",
        {0: t.node("ShaderNodeMixShader", {0: film, 1: clear, 2: shine}).outputs[0]},
    )
    mat.surface_render_method, mat.use_transparency_overlap = "BLENDED", False
    mat.use_transparent_shadow = True
    return mat


def _clear(names, kind=None):
    gone = [
        o
        for o in bpy.data.objects
        if MARK in o
        and set(names) & set(o[MARK].split("\n"))
        and kind in (None, o.get("mrelay_stuff", WATER))
    ]
    for old in gone:
        mesh, mats = old.data, [k for k in old.data.materials if k]
        bpy.data.objects.remove(old)
        bpy.data.meshes.remove(mesh)
        for mat in mats:
            if not mat.users:
                bpy.data.materials.remove(mat)
    return len(gone)


def _box(obj):
    """From below the ground to the top of a spilt pool."""
    shown = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
    corners = np.array([shown.matrix_world @ Vector(c) for c in shown.bound_box])
    low, high = corners.min(axis=0), corners.max(axis=0)
    if snow_field.TOP in obj:  # as it was before anything trod it flat, whatever the frame is now
        low[2], high[2] = -np.inf, obj[snow_field.TOP]
        return low, high
    return low - (0, 0, high[2] - low[2]), high


def _soles(things, mm, wet):
    out = []
    for obj in things:
        socks = [o for o in bpy.data.objects if o.get(stocking.MARK) == obj.name]
        out += [Sole(obj, sock, mm, wet) for sock in socks] or [Sole(obj, None, mm, wet)]
    return out


def _spill(ground, print_, seed, floor, uneven, mm):
    """What becomes of the water of one print: (how much, when it comes, when all is there), twice as fine."""
    _, (row, col), stands, first, last = print_
    # A rim that the water creeps into gets wet with its nearest neighbour.
    for _ in range(int(np.ceil(8 * mm / ground.cell))):
        for axis in (0, 1):
            for step in (-1, 1):
                first = np.where(stands > 1e-5, first, np.minimum(first, np.roll(first, step, axis)))
                last = np.where(stands > 1e-5, last, np.maximum(last, np.roll(last, step, axis)))
    free = np.ones(stands.shape, dtype=bool)
    here, there = _shared(free.shape, (row, col), ground.free.shape)
    free[here] = ground.free[there]
    first, last, free = (np.repeat(np.repeat(a, 2, 0), 2, 1) for a in (first, last, free))
    cell = ground.cell / 2 / mm
    film = snow_field._blur(np.repeat(np.repeat(stands, 2, 0), 2, 1), 1.2 / cell)
    start = 2 * (int(ground.base[1]) + row), 2 * (int(ground.base[0]) + col)

    def noise(k, wide):
        return _noise(1000 * seed + k, film.shape, wide / cell, start)

    if uneven:
        # Skin and boards are not flat: here more stays, there less.
        rough = 0.6 * noise(1, 22) + 0.6 * noise(2, 5)
        film = film * np.clip(1 + uneven * rough, 0.05, 2.0)
        if floor == FLOORS[0]:
            whole = film
            film = np.minimum(film, 1.2)
            # Pools here, small beads there: one size everywhere looks like a pattern.
            big = np.clip(0.5 + 2.5 * noise(3, 30), 0, 1)
            film = gather(film, cell, 15.0, 70.0) * big + gather(film, cell, 5.0, 25.0) * (1 - big)
            film = film if uneven >= 1 else whole + (film - whole) * uneven
        else:
            pores = np.clip(0.5 + 0.9 * uneven * noise(4, 6), 0.02, 1.4)
            film = drink(np.minimum(film, 1.2), cell, pores)
    film = np.where(free, np.minimum(film, 1.0), 0.0)
    return np.where(first < 1e8, film, 0.0), first, last


def _shared(shape, at, whole):
    """The part of a window at (row, column) that lies on the whole: (in the window, on the whole)."""
    here, there = [], []
    for n, a, most in zip(shape, at, whole, strict=True):
        low, high = max(a, 0), max(min(a + n, most), max(a, 0))
        here.append(slice(low - a, high - a))
        there.append(slice(low, high))
    return tuple(here), tuple(there)


def settle(ground, seed, floor, uneven, mm):
    """[(how much, when it comes, when all is there)] in layers, twice as fine as the ground.

    Each print is worked out by itself, so none changes one that was there before.
    """
    shape, out = tuple(2 * n for n in ground.free.shape), []
    for print_ in ground.prints(int(np.ceil(20 * mm / ground.cell))):
        layer, (row, col) = print_[:2]
        while len(out) <= layer:
            out.append((np.zeros(shape), np.full(shape, 1e9), np.full(shape, -1e9)))
        new = _spill(ground, print_, seed, floor, uneven, mm)
        here, there = _shared(new[0].shape, (2 * row, 2 * col), shape)
        # Too many in one another share the last layer: there the earlier ones stay as they are.
        room = (out[layer][0][there] < 0.01) & (new[0][here] > 0)
        for whole, part in zip(out[layer], new, strict=True):
            whole[there] = np.where(room, part[here], whole[there])
    return out


def _run(ctx, v):
    ctx.view_layer.update()
    things = toon_ops._targets(ctx, v["objects"], ("MESH",))
    names = [o.name for o in things]
    kind = v["stuff"]
    if v["remove"]:
        return Result(True, "湿脚印擦掉了", {"removed": _clear(names)})
    mm, scene = real_size.mm(ctx, 1.0), ctx.scene
    soles = _soles(things, mm, v["wet"])
    if not v["wet"] and all(s.when is None for s in soles):
        raise ValueError("脚是干的：先用 lookdev.snow_field 的 melt 让雪化了弄湿丝袜，或者把 wet 调大")
    fps = scene.render.fps / scene.render.fps_base
    soft, cell, level = v["soft"] * mm, v["fine"] * mm, v["ground"]
    still = not any(snow_field._moves(o) for o in things)
    frames = [scene.frame_current] if still else list(range(scene.frame_start, scene.frame_end + 1))
    share = 1.0 if still else 1 - np.exp(-1 / fps / TAKES)
    # Asked before the nodes are switched off that give the snow its height.
    snowy = [
        snow_field._shape(o, ctx.evaluated_depsgraph_get())
        for o in bpy.data.objects
        if snow_field.MARK in o and "from0" in o.data.attributes
    ]
    pools = [_box(o) for o in bpy.data.objects if snow_field.MARK in o and o.get("mrelay_stuff") == kind]
    dipped = {}
    drops = Drops(np.random.default_rng(v["seed"]), 0.0 if still else v["drips"], mm, fps)
    with snow_field._only(ctx, things):
        low, high = snow_field._reach(ctx, things, level + soft + 2 * mm, still)
        around = 60 * mm if drops.much else 20 * mm
        ground = Ground(low - around, high + around, cell, level)
        for points, tris in snowy:
            ground.cover(BVHTree.FromPolygons(points.tolist(), tris.tolist()))
        for frame in frames:
            if not still:
                scene.frame_set(frame)
            deps = ctx.evaluated_depsgraph_get()
            for n, sole in enumerate(soles):
                points, tris = sole.shape(deps)
                has = sole.water(frame)
                if pools:  # only what has been in it carries any of it on
                    been = dipped.setdefault(n, np.zeros(len(points), bool))
                    for low_, high_ in pools:
                        been |= ((points > low_) & (points < high_)).all(axis=1)
                    has = has * been
                gone = ground.tread(points, tris, has, soft, share, frame)
                sole.lost += gone / sole.size / HOLDS
                if drops.much:
                    for side in np.unique(sole.feet(points, tris)):
                        its = sole.foot == side
                        drops.watch((n, side), points[its], has[its], soft, level, frame)
    if ground.film.max() < 0.01:
        raise ValueError("没有湿的地方踩到干地面：检查 ground，或者看看走上干地面的时候袜子湿了没有")
    times = settle(ground, v["seed"], v["floor"], v["uneven"], mm)
    cell /= 2
    if drops.rows:
        free = np.repeat(np.repeat(ground.free, 2, 0), 2, 1)
        fell = np.zeros(free.shape), np.full(free.shape, 1e9), np.full(free.shape, -1e9)
        drops.stamp(*fell, free, ground.low, cell)
        times.append(fell)
    most = np.max([film for film, _, _ in times], axis=0)
    wet = most > 0.01
    y, x = np.nonzero(wet[:-1, :-1] | wet[1:, :-1] | wet[:-1, 1:] | wet[1:, 1:])
    nx = wet.shape[1]
    faces = np.stack([y * nx + x, y * nx + x + 1, (y + 1) * nx + x + 1, (y + 1) * nx + x], axis=1)
    used, faces = np.unique(faces, return_inverse=True)
    rows, cols = np.divmod(used, nx)
    places = np.stack(
        [
            ground.low[0] + cols * cell,
            ground.low[1] + rows * cell,
            np.full(len(used), level + v["lift"] * mm),
        ],
        axis=1,
    )
    _clear(names, kind)  # only now: had it failed, the old ones would still be there
    mesh = bpy.data.meshes.new("湿脚印")
    mesh.from_pydata(places.tolist(), [], faces.reshape(-1, 4).tolist())
    mesh.shade_smooth()
    # Long ago, but nothing against the time that a print takes which does not dry.
    for end, (film, first, last) in zip(ENDS, times, strict=False):
        begins = LONG_AGO if still else first[rows, cols]
        till = LONG_AGO + 1 if still else last[rows, cols]
        for name, value in (("most", film[rows, cols]), ("from", begins), ("till", till)):
            data = mesh.attributes.new(name + end, "FLOAT", "POINT").data
            data.foreach_set("value", np.broadcast_to(value, len(used)).astype(np.float32))
    mesh.materials.append(material(mm, v["dark"], v["floor"]) if kind == WATER else goo.material(ctx, kind))
    made = bpy.data.objects.new("湿脚印", mesh)
    made[MARK], made["mrelay_stuff"] = "\n".join(names), kind
    made.visible_shadow = kind != WATER
    scene.collection.objects.link(made)
    dries = 1e9 if still or not v["dry"] else v["dry"] * fps
    thick_mod = made.modifiers.new("湿脚印", "NODES")
    thick_mod.node_group = group()
    given = {"几帧干": dries, "厚": 0.0, "少于就没有": 0.0}
    if kind != WATER:
        given |= {"厚": 2.2 * mm, "少于就没有": 0.12}
    for item in thick_mod.node_group.interface.items_tree:
        if item.name in given:
            getattr(thick_mod.properties.inputs, item.identifier).value = given[item.name]
    ctx.view_layer.update()
    area = float((most > 0.1).sum()) * (v["fine"] / 2) ** 2 / 100
    said = f"湿脚印一共 {area:.0f} 平方厘米，最湿 {most.max():.2f}{real_size.note(ctx, things)}"
    return Result(True, said, {"object": made.name, "wettest": float(most.max())})


REGISTRY.add(
    Operation(
        id="lookdev.wet_prints",
        label="湿脚印",
        description="湿的脚踩到干地面，留下湿脚印：越走越淡，从边上往里干掉。踩过雪、雪化了弄湿的丝袜直接用；"
        "光脚或鞋把 wet 调大。照动画算一遍，之后时间轴随便拖。只管平的地面，地面自己的材质不动",
        params=(
            Param("objects", "str", "谁的脚，逗号分隔；留空为选中的", default=""),
            Param("ground", "float", "地面多高，场景单位", default=0.0),
            Param(
                "wet",
                "float",
                "一开始就有多湿，0 到 1；0 只算雪化出来的水，1 像刚洗完澡",
                default=0.0,
                min=0.0,
                max=1.0,
            ),
            Param(
                "stuff",
                "enum",
                "脚上带的是什么：水，或者踩过的酸奶、蜂蜜。水和酸奶各算一次，可以叠在一起",
                default=WATER,
                choices=(WATER, *goo.KINDS),
            ),
            Param("dry", "float", "一个湿透的脚印多少秒干掉；0 不会干", default=60.0, min=0.0, max=1e6),
            Param("dark", "float", "湿的地方变深几分：木头、水泥深，瓷砖浅", default=0.5, min=0.0, max=1.0),
            Param("soft", "float", "脚底踩下去压平多少，毫米", default=6.0, min=0.1, max=100.0),
            Param(
                "floor",
                "enum",
                "什么地面：光滑的（木地板、瓷砖）水会收成一片片水洼和水珠；吸水的（石头、水泥）渗开，边是毛的",
                default=FLOORS[0],
                choices=FLOORS,
            ),
            Param("uneven", "float", "水有多不均匀，几分；0 是一整片平的", default=1.0, min=0.0, max=2.0),
            Param("drips", "float", "抬脚滴水、落脚溅水，几分；0 没有", default=1.0, min=0.0, max=10.0),
            Param(
                "fine",
                "float",
                "一格多少毫米，越小越细越慢；水的细节再细一倍",
                default=2.0,
                min=0.2,
                max=100.0,
            ),
            Param(
                "lift", "float", "水膜离地面多高，毫米；和地面闪在一起时调大", default=0.3, min=0.0, max=10.0
            ),
            *thick._REST,
        ),
        run=_run,
    )
)

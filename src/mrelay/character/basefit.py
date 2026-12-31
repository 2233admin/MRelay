"""Bring a finished base body to the proportions read off a sheet: every section is measured on the base, compared with
the drawing and scaled to it. Only points move, so edge flow, hands and feet of the base stay. Pure NumPy.

A base is a closed quad body with its joints as numbers {neck, shoulder, elbow, wrist, tip, hip, knee, ankle: [x, y, z]}
of its left half, in metres, facing -y, standing on z = 0. The drawing is what `figure.read` takes.
"""

import numpy as np

ARM = ("shoulder", "elbow", "wrist")
HEIGHTS = ("脚背", "脚踝", "小腿肚", "膝", "胯", "臀", "腰", "胸下沿", "胸", "肩关节", "肩头", "脖子")
FOLD = 7  # its place among the heights of `structure`
NECK = (0.44, 0.42)  # of the width and the depth of the head: the slimmest among the bodies measured


def _unit(v):
    return v / np.linalg.norm(v)


def _ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def triangles(faces):
    return np.vstack([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]]) if faces.shape[1] == 4 else faces


def outlines(p, tri, at, normal):
    """The closed outlines a plane cuts out of a surface, each as its points."""
    s = (p - at) @ normal
    low = s[tri] < 0
    tri = tri[low.any(1) & ~low.all(1)]
    keys, spots = [], []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        i, j = np.minimum(tri[:, a], tri[:, b]), np.maximum(tri[:, a], tri[:, b])
        cut = (s[i] < 0) != (s[j] < 0)
        t = np.where(cut, s[i] / np.where(cut, s[i] - s[j], 1), 0)[:, None]
        keys.append(np.where(cut, i * len(p) + j, -1))
        spots.append(p[i] + (p[j] - p[i]) * t)
    keys, spots = np.concatenate(keys), np.concatenate(spots)
    n = len(tri)
    real = keys >= 0
    names, first, back = np.unique(keys[real], return_index=True, return_inverse=True)
    ids = np.full(len(keys), -1)
    ids[real] = back
    ids, spots = ids.reshape(3, n).T, spots[real][first]
    root = np.arange(len(names))
    pairs = np.sort(ids, 1)[:, 1:]
    while True:  # the smallest name runs along each outline
        low = root[pairs].min(1)
        new = root.copy()
        np.minimum.at(new, pairs[:, 0], low)
        np.minimum.at(new, pairs[:, 1], low)
        new = new[new]
        if (new == root).all():
            return [spots[root == k] for k in np.unique(root)]
        root = new


def _spot(joints, chain, t):
    a, b, c = (np.asarray(joints[k], float) for k in chain)
    t = np.asarray(t, float)[..., None]
    return np.where(t <= 1, a + (b - a) * t, b + (c - b) * (t - 1))


def _frame(joints, chain, k):
    """(along, sideways, back) of one bone of a limb."""
    way = _unit(np.asarray(joints[chain[k + 1]], float) - np.asarray(joints[chain[k]], float))
    side = _unit(np.cross([0, 1.0, 0], way))
    side = side * np.sign(side[0] or 1)
    return way, side, np.cross(way, side) * np.sign(np.cross(way, side)[1])


def _cut(p, tri, at, normal):
    """Every place where a plane crosses the edges of these triangles."""
    s = (p - at) @ normal
    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = edges[(s[edges[:, 0]] < 0) != (s[edges[:, 1]] < 0)]
    a, b = edges.T
    return p[a] + (p[b] - p[a]) * (s[a] / (s[a] - s[b]))[:, None]


def contours(p, tri, levels, crotch):
    """[inner, outer, front, back] of the left half at every height: what a front and a side view show of it."""
    out = []
    for z in levels:
        q = _cut(p, tri, np.array([0, 0, z]), np.eye(3)[2])
        q = q[q[:, 0] > -1e-6]
        if len(q) < 3:
            out.append([np.nan] * 4)
            continue
        out.append([0 if z >= crotch else q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()])
    return np.array(out)


def rounds_of(p, tri, joints, keys):
    """[(sideways middle, half width, back middle, half depth)] of the arm, across its own line at every share of it."""
    out = []
    for key in keys:
        way, side, back = _frame(joints, ARM, int(key > 1))
        q = _cut(p, tri, _spot(joints, ARM, key), way) - _spot(joints, ARM, key)
        a, d = q @ side, q @ back
        out.append([(a.max() + a.min()) / 2, np.ptp(a) / 2, (d.max() + d.min()) / 2, np.ptp(d) / 2])
    return np.array(out)


def _steady(x, y):
    """A smooth rising function through points, without overshoot (Fritsch and Carlson)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    if (d <= 0).any():
        raise ValueError("结构点的上下顺序不对")
    m = np.r_[
        d[0], 3 * (h[:-1] + h[1:]) / ((2 * h[1:] + h[:-1]) / d[:-1] + (h[1:] + 2 * h[:-1]) / d[1:]), d[-1]
    ]

    def value(q):
        i = np.clip(np.searchsorted(x, q) - 1, 0, len(h) - 1)
        t = (q - x[i]) / h[i]
        inside = (
            (1 + 2 * t) * (1 - t) ** 2 * y[i]
            + t * (1 - t) ** 2 * h[i] * m[i]
            + t * t * (3 - 2 * t) * y[i + 1]
            + t * t * (t - 1) * h[i] * m[i + 1]
        )
        return np.where(
            q < x[0], y[0] + (q - x[0]) * m[0], np.where(q > x[-1], y[-1] + (q - x[-1]) * m[-1], inside)
        )

    return value


def skin_over(p, tri, x, z):
    """How high the skin goes at `x` beside the middle, on the outline that passes the height `z`: over the armpit that
    is the top of the shoulder, never the ear."""
    rings = outlines(p, tri, np.array([x, 0, 0]), np.eye(3)[0])
    rings = [r for r in rings if r[:, 2].max() > z]
    return float(min(rings, key=lambda r: r[:, 2].min())[:, 2].max()) if rings else np.inf


def structure(levels, lines, joints, crotch):
    """The heights that make a figure: calf, seat, waist, bust and the fold under it, found on its contours."""
    _, outer, front, back = np.asarray(lines).T
    tall = joints["neck"][2]

    def pick(low, high, v):
        k = np.flatnonzero((levels > low) & (levels < high) & np.isfinite(v))
        return levels[k[np.argmax(v[k])]] if len(k) else (low + high) / 2

    calf = pick(joints["ankle"][2] + 0.04 * tall, joints["knee"][2] - 0.04 * tall, back)
    seat = pick(crotch + 0.005 * tall, crotch + 0.12 * tall, back)
    waist = pick(crotch + 0.14 * tall, crotch + 0.28 * tall, -outer)
    bust = pick(waist + 0.04 * tall, joints["shoulder"][2] + 0.01 * tall, -front)
    chord = np.interp(levels, [waist, bust], np.interp([waist, bust], levels, front))
    fold = pick(waist + 0.02 * tall, bust - 0.02 * tall, front - chord)  # where the breast leaves the ribs
    return [
        0.45 * joints["ankle"][2],
        joints["ankle"][2],
        calf,
        joints["knee"][2],
        crotch,
        seat,
        waist,
        fold,
        bust,
        joints["shoulder"][2],
        joints["neck"][2],
    ]


def _ribs(levels, front, fold, shoulder):
    """(the front of the chest without the breasts, how far these stand out before it) at every level."""
    wall = np.interp(levels, [fold, shoulder], np.interp([fold, shoulder], levels, front))
    wall = np.where((levels > fold) & (levels < shoulder), np.maximum(wall, front), front)
    return wall, wall - front


def _smooth(keys, rows, at):
    """Rows of a table at `at`, without corners at the rows."""
    fine = np.linspace(keys[0], keys[-1], 241)
    pad = 9
    k = np.exp(-(np.arange(-pad, pad + 1) ** 2) / (2 * 3.0**2))
    out = []
    for column in np.asarray(rows, float).T:
        line = np.pad(np.interp(fine, keys, column), pad, mode="reflect", reflect_type="odd")
        out.append(np.interp(at, fine, np.convolve(line, k / k.sum(), "valid")))
    return np.stack(out, -1)


def arm_share(p, faces, joints):
    """How much each point of the right half goes with the arm: 1 on the arm, 0 on the trunk, even between them."""
    s, e = (np.asarray(joints[k], float) for k in ARM[:2])
    t = (p - s) @ (e - s) / ((e - s) @ (e - s))
    edges = np.unique(
        np.sort(np.vstack([faces[:, [k, (k + 1) % faces.shape[1]]] for k in range(faces.shape[1])]), 1),
        axis=0,
    )
    far = (t > 0.4) & (p[:, 0] > 0)  # p is folded: both halves lie on this side, as pieces of their own
    keep = edges[far[edges].all(1)]
    name = np.arange(len(p))
    while True:
        low = name[keep].min(1)
        new = name.copy()
        np.minimum.at(new, keep[:, 0], low)
        np.minimum.at(new, keep[:, 1], low)
        new = new[new]
        if (new == name).all():
            break
        name = new
    wrist = np.linalg.norm(p - joints["wrist"], axis=1) < 0.3 * np.linalg.norm(
        np.subtract(joints["wrist"], joints["elbow"])
    )
    arm = far & np.isin(name, name[wrist & far])
    trunk = (t < -0.12) | (p[:, 0] < 0.6 * s[0]) | (far & ~arm)
    w = np.where(arm, 1.0, np.where(trunk, 0.0, 0.5))
    free = ~arm & ~trunk
    count = np.bincount(edges.ravel(), minlength=len(p))
    for _ in range(400):
        total = np.bincount(edges[:, 0], w[edges[:, 1]], len(p)) + np.bincount(
            edges[:, 1], w[edges[:, 0]], len(p)
        )
        w[free] = (total / np.maximum(count, 1))[free]
    return _ease(w)


def _limb(p, base, want, keys, have, goal):
    """The arm: each bone carries its points along, sections scaled, the elbow blended, the hand turned as a whole."""
    t = []
    for k in (0, 1):
        a, b = np.asarray(base[ARM[k]], float), np.asarray(base[ARM[k + 1]], float)
        t.append(k + (p - a) @ (b - a) / ((b - a) @ (b - a)))
    k = _ease((t[0] - 0.8) / 0.4)
    at = np.clip(t[0] * (1 - k) + t[1] * k, keys[0], keys[-1])
    size = _smooth(keys, goal[:, [1, 3]] / have[:, [1, 3]], at)
    mid, bow = _smooth(keys, have[:, [0, 2]], at), _smooth(keys, goal[:, [0, 2]], at)
    out = []
    for j in (0, 1):
        a, b = np.asarray(base[ARM[j]], float), np.asarray(want[ARM[j]], float)
        way, side, back = _frame(base, ARM, j)
        way2, side2, back2 = _frame(want, ARM, j)
        long = np.linalg.norm(np.subtract(want[ARM[j + 1]], want[ARM[j]]))
        long = long / np.linalg.norm(np.subtract(base[ARM[j + 1]], base[ARM[j]]))
        flat = np.stack([(p - a) @ side, (p - a) @ back], 1)
        flat = (flat - mid) * size + bow
        out.append(b + ((p - a) @ way * long)[:, None] * way2 + flat[:, :1] * side2 + flat[:, 1:] * back2)
    new = out[0] * (1 - k[:, None]) + out[1] * k[:, None]
    # The hand keeps its form; at the wrist it has the size of the wrist, so the two never part.
    ends = ("elbow", "wrist", "tip")
    was, now = np.asarray(base["wrist"], float), np.asarray(want["wrist"], float)
    hand = np.linalg.norm(np.subtract(want["tip"], want["wrist"])) / np.linalg.norm(
        np.subtract(base["tip"], base["wrist"])
    )
    turned = now + hand * (p - was) @ np.stack(_frame(base, ends, 1)).T @ np.stack(_frame(want, ends, 1))
    grip = _ease((t[1] - 1.9) / 0.3)[:, None]
    return new * (1 - grip) + turned * grip


def settle(drawn, base, arm, keys, foot, head=None):
    """(half widths of the arm, foot length, neck, [what was changed]): the drawing where it is possible for a body.

    A drawn joint may be slimmer or stouter than that of the base together with the flesh around it, not by itself; a
    foot is no shorter than on the base; a neck carries the head. `head`: [half width, depth] of the head it gets."""
    said = []
    thick = np.interp(keys, *np.asarray(drawn["arm"], float).T)
    size = thick / arm[:, 1]
    free = np.clip(size, 0.96 * np.median(size), 1.04 * np.median(size))
    if (np.abs(size / free - 1) > 0.02).any():
        k = int(np.argmax(np.abs(size / free - 1)))
        said.append(f"arm at {keys[k]:.2f}: drawn {size[k] / np.median(size):.2f} of its surroundings")
    least = 0.97 * foot * drawn["joints"]["knee"][2] / base["knee"][2]
    long = max(drawn["foot"], least)
    if long > drawn["foot"]:
        said.append(f"foot {1000 * drawn['foot']:.0f} -> {1000 * long:.0f} mm")
    neck = [drawn["neck"], drawn["neck"]]
    if head:
        neck = [max(drawn["neck"], NECK[0] * head[0]), max(drawn["neck"], NECK[1] * head[1] / 2)]
        if neck[0] > drawn["neck"]:
            said.append(f"neck {2000 * drawn['neck']:.0f} -> {2000 * neck[0]:.0f} mm wide")
    return free * arm[:, 1], long, neck, said


def fit(p, faces, base, drawn, head=None, rounds=4):
    """(points, joints, report): the base with the contours of the drawing.

    `base`: its joints from `anatomy.landmarks`; `drawn`: what `bodyread.read` found. First the places that make a
    figure go to their heights, then every contour is met along its whole length. How thick an arm is from front to
    back the drawing does not show: that is taken over from the base, as is all form between the contours."""
    p = np.asarray(p, float)
    tri = triangles(faces)
    sign = np.where(p[:, 0] < 0, -1.0, 1.0)
    fold = np.stack([sign, np.ones(len(p)), np.ones(len(p))], 1)
    q = p * fold
    share = arm_share(q, faces, base)
    crotch = base["crotch"][2]
    trunk = tri[(share[tri] < 0.5).all(1)]
    arms = tri[(share[tri] > 0.5).all(1) & (p[tri][:, :, 0] > 0).all(1)]
    levels = np.linspace(0.35 * base["ankle"][2], base["neck"][2] + 0.01, 150)
    have = contours(p, trunk, levels, crotch)
    want = {k: list(v) for k, v in drawn["joints"].items()}
    # The neck begins as far over the shoulders as it does on the base; hair hides it in most drawings.
    top = skin_over(p, tri, base["shoulder"][0], base["armpit"][2])
    size = (drawn["top"] - want["shoulder"][2]) / (top - base["shoulder"][2])
    want["neck"] = [0.0, 0.0, drawn["top"] + float(np.clip(size, 0.7, 1.3)) * (base["neck"][2] - top)]

    # The drawing in the same terms.
    side, leg, body = (np.asarray(drawn[k], float) for k in ("side", "leg", "trunk"))
    at = lambda table, k, z: np.interp(z, table[::-1, 0], table[::-1, k])  # noqa: E731
    fine = np.linspace(0.35 * want["ankle"][2], want["neck"][2], 400)
    seen = np.stack(
        [
            np.where(fine < drawn["crotch"], at(leg, 1, fine), 0),
            np.where(fine < drawn["crotch"], at(leg, 2, fine), at(body, 1, fine)),
            at(side, 1, fine),
            at(side, 2, fine),
        ],
        1,
    )
    seen[fine > drawn["clear"], 1] = np.nan  # the arm lies before it
    # On the base the arm lies where the shoulder lets it; the drawing has no depth for it.
    scale = want["neck"][2] / base["neck"][2]
    # Shoulders hang on the back: measured from the middle of the trunk they went forward with the chest.
    shift = np.interp(want["shoulder"][2], fine, seen[:, 3]) - scale * np.interp(
        base["shoulder"][2], levels, have[:, 3]
    )
    for k in (*ARM, "tip"):
        want[k][1] = float(scale * base[k][1] + shift)
    if None not in drawn["hand"]:  # where the hand is seen from the side, the arm goes there
        wrist, palm = drawn["hand"]
        want["elbow"][1] = float(want["shoulder"][1] + 0.35 * (wrist - want["shoulder"][1]))
        want["wrist"][1], want["tip"][1] = wrist, wrist + 1.7 * (palm - wrist)

    if head is None:  # it keeps its own
        own = q[q[:, 2] > base["chin"][2]]
        size = (drawn["height"] - want["neck"][2]) / (base["crown"][2] - base["neck"][2])
        head = [size * float(own[:, 0].max()), size * float(np.ptp(own[:, 1]))]
    foot_was = np.ptp(q[q[:, 2] < 0.6 * base["ankle"][2]][:, 1])
    keys = np.array([0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5, 1.7, 1.85, 2.0])
    arm = rounds_of(p, arms, base, keys)
    thick, foot_long, neck, changed = settle(drawn, base, arm, keys, foot_was, head)
    zs, zt = structure(levels, have, base, crotch), structure(fine, seen, want, drawn["crotch"])
    length = foot_long / foot_was
    zt[0] = zs[0] * length
    zs.insert(-1, top)
    zt.insert(-1, drawn["top"])
    for whose, z in (("素体", zs), ("图", zt)):
        if (np.diff(z) <= 0).any():
            k = int(np.argmax(np.diff(z) <= 0))
            raise ValueError(
                f"{whose}上{HEIGHTS[k + 1]}（{z[k + 1]:.3f} 米）不比{HEIGHTS[k]}（{z[k]:.3f} 米）高，认错了"
            )
    lift, drop = _steady(zs, zt), _steady(zt, zs)
    heights = np.linspace(want["ankle"][2], want["neck"][2], 90)
    goal = np.stack(
        [np.interp(heights, fine[ok := np.isfinite(seen[:, k])], seen[ok, k]) for k in range(4)], 1
    )
    met = np.stack([np.interp(drop(heights), levels, have[:, k]) for k in range(4)], 1)
    hidden = heights > drawn["clear"]
    # Over the armpit: from the last width that can be seen to the shoulders and the neck.
    necks = contours(p, trunk, base["neck"][2] + np.linspace(0, 0.02, 5) * base["neck"][2], crotch)
    slim = neck[0] / np.nanmin(necks[:, 1])
    deep = 2 * neck[1] / np.nanmin(np.ptp(necks[:, 2:], axis=1))
    last = np.flatnonzero(~hidden)[-1]
    ratio = np.interp(
        heights[hidden],
        [heights[last], want["shoulder"][2], want["neck"][2]],
        [goal[last, 1] / met[last, 1], want["shoulder"][0] / base["shoulder"][0], slim],
    )
    goal[hidden, 1] = met[hidden, 1] * ratio
    # The front of the neck is under the locks; its back is seen, and a neck is as deep as the base says.
    over = _ease((heights - want["shoulder"][2]) / (want["neck"][2] - want["shoulder"][2]))
    ahead = goal[:, 3] - np.ptp(met[:, 2:], axis=1) * deep
    goal[:, 2] = goal[:, 2] * (1 - over) + ahead * over
    want["neck"][1] = float(goal[-1, 2:].mean())

    aim = np.stack([0 * keys, thick, arm[:, 2] * scale, arm[:, 3] * thick / arm[:, 1]], 1)
    ask, ask_arm = goal.copy(), aim.copy()
    ribs, out_was = _ribs(heights, met[:, 2], zt[FOLD], want["shoulder"][2])
    # The fold before the armpit stands in front of the ribs too, but it goes with the arm.
    pit = np.asarray(base["armpit"], float)
    chest = _ease(np.hypot(q[:, 0] - pit[0], q[:, 2] - pit[2]) / (0.6 * pit[0]))
    said = {}
    for _ in range(rounds):
        level = lift(q[:, 2])
        near = np.clip(level, heights[0], heights[-1])
        a, b = _smooth(heights, met, near), _smooth(heights, ask, near)
        x = b[:, 0] + (q[:, 0] - a[:, 0]) * (b[:, 1] - b[:, 0]) / (a[:, 1] - a[:, 0])
        # The ribs go from the back to where the breasts begin; only what stands before them grows as breasts do.
        ribs_now, out_now = _ribs(heights, ask[:, 2], zt[FOLD], want["shoulder"][2])
        more = np.clip((out_now + 0.002) / (out_was + 0.002), 0.2, 5)
        wall, wall_now, more = _smooth(heights, np.stack([ribs, ribs_now, more], 1), near).T
        y = wall_now + (q[:, 1] - wall) * (b[:, 3] - wall_now) / (a[:, 3] - wall)
        more = 1 + (more - 1) * chest
        y = np.where(q[:, 1] < wall, wall_now + (q[:, 1] - wall) * more, y)
        new = np.stack([x, y, level], 1)
        # The foot keeps its form and gets its length.
        foot = _ease((1.0 * base["ankle"][2] - q[:, 2]) / (0.45 * base["ankle"][2]))[:, None]
        stood = np.stack(
            [
                want["ankle"][0] + (q[:, 0] - base["ankle"][0]) * length,
                want["ankle"][1] + (q[:, 1] - base["ankle"][1]) * length,
                q[:, 2] * length,
            ],
            1,
        )
        new = new * (1 - foot) + stood * foot
        # So does the head, as large as the drawing leaves room for.
        size = (drawn["height"] - want["neck"][2]) / (base["crown"][2] - base["neck"][2])
        up = _ease((q[:, 2] - base["neck"][2]) / (0.35 * (base["chin"][2] - base["neck"][2])))[:, None]
        new = new * (1 - up) + (np.asarray(want["neck"]) + size * (q - np.asarray(base["neck"]))) * up
        wing = _limb(q, base, want, keys, arm, ask_arm)
        new = new * (1 - share[:, None]) + wing * share[:, None]
        new[:, 0] = np.where(np.abs(p[:, 0]) < 1e-6, 0, np.maximum(new[:, 0], 5e-4))
        out = new * fold
        got = contours(out, trunk, heights, drawn["crotch"])
        got_arm = rounds_of(out, arms, want, keys)
        off = np.nan_to_num(got - goal)
        off[hidden, :2] = 0
        ask -= 0.8 * off
        off_arm = got_arm - aim
        ask_arm -= 0.8 * off_arm
        # What is said is measured against the drawing itself, never against the goal made from it.
        told = np.abs(got - np.stack([np.interp(heights, fine, seen[:, k]) for k in range(4)], 1))
        plain = heights < want["shoulder"][2]
        said = {
            name: [round(1000 * float(np.nanmean(v)), 2), round(1000 * float(np.nanmax(v)), 2)]
            for name, v in (
                ("front view", told[~hidden, :2]),
                ("side view", told[plain, 2:]),
                ("arm", np.abs(got_arm[:, 1] - thick)),
            )
        }
    return out, want, said | {"changed": changed}


def harmed(p, q, faces, joints, most=25.0):
    """{part: how many edges} that the fit folded by more than `most` degrees over what they were on the base: a contour
    can be met to a tenth of a millimetre by a surface that is crushed between its lines."""

    sides = faces.shape[1]

    def fold(p):
        a, b, c, d = (p[faces[:, i]] for i in (0, 1, 2, sides - 1))
        n = _unit(np.cross(c - a, d - b) if sides == 4 else np.cross(b - a, c - a))
        ends = np.sort(np.stack([faces, np.roll(faces, -1, 1)], -1).reshape(-1, 2), 1)
        order = np.lexsort(ends.T)
        ends, own = ends[order], np.repeat(np.arange(len(faces)), sides)[order]
        two = np.flatnonzero((ends[1:] == ends[:-1]).all(1))
        turn = (n[own[two]] * n[own[two + 1]]).sum(1)
        return ends[two], np.degrees(np.arccos(np.clip(turn, -1, 1)))

    ends, before = fold(np.asarray(p, float))
    worse = fold(np.asarray(q, float))[1] - before > most
    high = np.asarray(p, float)[ends[worse], 2].mean(1)
    parts = (("legs", "crotch"), ("trunk", "armpit"), ("shoulders", "neck"), ("head", "crown"))
    out, low = {}, -np.inf
    for name, top in parts:
        level = joints[top][2] if name != "head" else np.inf
        if many := int(((high > low) & (high <= level)).sum()):
            out[name] = many
        low = level
    return out


def headless(p, faces, base, fitted, rim, front, back, rows=4):
    """(points, faces) of the fitted body without the head of the base, its neck led to `rim`, the open edge of another
    head. `front`, `back`: the heights on the base where the neck is cut, below the chin and at the nape."""
    y = base["neck"][1]
    neck = np.abs(p[:, 0]) < 0.6 * base["shoulder"][0]
    span = np.ptp(p[neck & (np.abs(p[:, 2] - base["neck"][2]) < 0.01)][:, 1]) / 2
    cut = np.interp(p[:, 1], [y - span, y + span], [front, back])
    faces = faces[(p[faces][:, :, 2] < cut[faces]).all(1)]
    name = np.arange(len(p))
    while True:
        low = name[faces].min(1)
        new = name.copy()
        for k in range(faces.shape[1]):
            np.minimum.at(new, faces[:, k], low)
        new = new[new]
        if (new == name).all():
            break
        name = new
    faces = faces[name[faces[:, 0]] == name[np.argmin(p[:, 2])]]
    sides = faces.shape[1]
    pairs = np.vstack([faces[:, [k, (k + 1) % sides]] for k in range(sides)])
    order = np.sort(pairs, 1)
    _, back_, count = np.unique(order, axis=0, return_inverse=True, return_counts=True)
    edge = dict(pairs[count[back_.ravel()] == 1].tolist())  # finger tips may be open too, below the neck
    loop = [max(edge, key=lambda i: p[i, 2])]
    while (after := edge.get(loop[-1])) != loop[0]:
        if after is None or len(loop) > len(edge):
            raise ValueError("脖子切出来不是一圈，调一下 front 和 back")
        loop.append(after)
    if any(p[i, 2] > 0.97 * base["neck"][2] for i in edge.keys() - set(loop)):
        raise ValueError("脖子切出来不是一圈，调一下 front 和 back")
    start = fitted[loop]
    middle = rim.mean(0)
    turn = np.arctan2(rim[:, 0] - middle[0], middle[1] - rim[:, 1])
    k = np.argsort(turn)
    here = start.mean(0)
    want = np.arctan2(start[:, 0] - here[0], here[1] - start[:, 1])
    end = np.stack([np.interp(want, turn[k], rim[k][:, i], period=2 * np.pi) for i in range(3)], 1)
    points, last = [fitted], np.array(loop)
    made = [faces]
    total = len(fitted)
    for t in np.linspace(0, 1, rows + 1)[1:]:
        points.append(start + (end - start) * t)
        now = np.arange(total, total + len(loop))
        four = np.stack([np.roll(last, -1), last, now, np.roll(now, -1)], 1)
        made.append(four if sides == 4 else triangles(four))
        last, total = now, total + len(loop)
    points, faces = np.vstack(points), np.vstack(made)
    used, faces = np.unique(faces, return_inverse=True)
    return points[used], faces.reshape(-1, sides)

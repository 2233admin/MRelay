"""Find the joints of any standing body in an A pose by itself and say how it is built, as ratios that hold for people
whatever the style: how thick a joint is next to the flesh around it, how long a hand is next to its forearm, where the
ear sits. How tall the head or how long the legs are is the drawing's business and is reported apart. Pure NumPy.

The body faces -y, stands on z = 0, x > 0 is its left side; quads or triangles, any density.
"""

import heapq

import numpy as np

from ..tailor import tape
from . import basefit, pose

LEG = ("hip", "knee", "ankle")


def _reach(p, faces, start):
    """How far every point is from `start` along the edges."""
    k = faces.shape[1]
    pairs = np.unique(np.sort(np.vstack([faces[:, [i, (i + 1) % k]] for i in range(k)]), 1), axis=0)
    long = np.linalg.norm(p[pairs[:, 0]] - p[pairs[:, 1]], axis=1)
    order = np.argsort(np.r_[pairs[:, 0], pairs[:, 1]], kind="stable")
    to, cost = np.r_[pairs[:, 1], pairs[:, 0]][order], np.r_[long, long][order]
    first = np.searchsorted(np.r_[pairs[:, 0], pairs[:, 1]][order], np.arange(len(p) + 1))
    first, to, cost = first.tolist(), to.tolist(), cost.tolist()
    far = [np.inf] * len(p)
    far[start] = 0.0
    heap = [(0.0, start)]
    while heap:
        d, a = heapq.heappop(heap)
        if d > far[a]:
            continue
        for i in range(first[a], first[a + 1]):
            b, e = to[i], d + cost[i]
            if e < far[b]:
                far[b] = e
                heapq.heappush(heap, (e, b))
    return np.array(far)


def _girth(ring, normal):
    """(centre, thickness, longer over shorter) of an outline: the round of the same area, however it is turned."""
    middle = (ring.max(0) + ring.min(0)) / 2
    side = basefit._unit(np.cross([0, 1.0, 0], normal))
    flat = np.stack([(ring - middle) @ side, (ring - middle) @ np.cross(normal, side)], 1)
    flat = flat[np.argsort(np.arctan2(flat[:, 1], flat[:, 0]))]
    x, y = flat.T
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    cross = x * y2 - x2 * y
    area = cross.sum() / 2
    centre = np.array([((x + x2) * cross).sum(), ((y + y2) * cross).sum()]) / (6 * area)
    turned = flat @ np.stack([np.cos(a := np.linspace(0, np.pi, 24, endpoint=False)), np.sin(a)])
    long = np.ptp(turned, axis=0)
    return (
        middle + centre[0] * side + centre[1] * np.cross(normal, side),
        2 * float(np.sqrt(area / np.pi)),
        float(long.max() / long.min()),
    )


def _nearest(p, tri, at, normal):
    rings = [r for r in basefit.outlines(p, tri, at, normal) if len(r) > 5]
    if not rings:
        raise ValueError("这里切不到完整的一圈")
    return min(rings, key=lambda r: np.linalg.norm((r.max(0) + r.min(0)) / 2 - at))


def _first(found, what):
    for x in found:
        return x
    raise ValueError(f"找不到{what}：身体要是一整张网，站 A 字，两腿分开，手臂不贴身，脸朝 -Y")


def welded(p, faces):
    """The body as one skin: an imported one is often split along the seams of its texture."""
    tall = np.ptp(p[:, 2])
    _, first, name = np.unique(np.round(p / tall, 6), axis=0, return_index=True, return_inverse=True)
    if len(first) == len(p):
        return p, faces
    faces = name.ravel()[faces]
    whole = (faces != np.roll(faces, 1, 1)).all(1)
    return p[first], faces[whole]


def _narrows(p):
    """Whether a body, from its top down to where the arms are widest, grows narrow once: then there is a neck under a
    head. One that ends in its neck only widens; a small hole in a crown does not make it one."""
    top, step = p[:, 2].max(), 0.02 * np.ptp(p[:, 2])
    k = ((top - p[:, 2]) / step).astype(int)
    wide = np.array([np.abs(p[k == i, 0]).max(initial=0) for i in range(25)])
    wide = np.where(wide > 0, wide, np.roll(wide, 1))[: int(np.argmax(wide)) + 1]
    return bool((wide < 0.8 * np.maximum.accumulate(wide)).any())


def headed(p, faces):
    """(points, faces, True) of a body that ends in an open neck, with an egg of a head put on it, so that it can be
    measured like any other; the points it had stay first. (p, faces, False) of one that has its head."""
    pairs, k = (
        np.vstack([faces[:, [k, (k + 1) % faces.shape[1]]] for k in range(faces.shape[1])]),
        faces.shape[1],
    )
    _, back, times = np.unique(np.sort(pairs, 1), axis=0, return_inverse=True, return_counts=True)
    after = dict(pairs[times[back.ravel()] == 1].tolist())
    tall, loops = np.ptp(p[:, 2]), []
    while after:
        loop = [next(iter(after))]
        while (then := after.pop(loop[-1], None)) is not None and then != loop[0]:
            loop.append(then)
        if then is not None and len(loop) > 5:
            loops.append(loop)
    necks = [
        r for r in loops if p[r, 2].min() > p[:, 2].max() - 0.05 * tall and np.ptp(p[r, 0]) > 0.03 * tall
    ]
    necks = [r for r in necks if p[r, 0].min() < 0 < p[r, 0].max()]
    if not necks or _narrows(p):
        return p, faces, False
    last = np.array(max(necks, key=lambda r: p[r, 2].mean()))
    rim = p[last]
    middle, wide = rim.mean(0), np.ptp(rim[:, 0]) / 2
    # As on five bodies of real and drawn build: the head from the chin up is 0.16 of the height to it (0.12 to 0.21),
    # 0.95 as wide as it is high and 1.05 as deep. It only holds the place of the head that will be put there.
    high = 0.16 * middle[2]
    turn = np.arctan2(rim[:, 1] - middle[1], rim[:, 0] - middle[0])
    points, made, total = [p], [faces], len(p)
    for t in np.r_[0.02, np.linspace(0.06, 0.97, 22)]:
        size = max(wide, 0.5 * high * np.sqrt(1 - (2 * t - 1) ** 2))
        ring = [
            np.cos(turn) * size * 0.95,
            np.sin(turn) * size * 1.05 - 0.15 * high * min(1, 8 * t),
            0 * turn + high * t,
        ]
        points.append(np.stack(ring, 1) + middle)
        now = np.arange(total, total + len(last))
        four = np.stack([np.roll(last, -1), last, now, np.roll(now, -1)], 1)
        made.append(four if k == 4 else basefit.triangles(four))
        last, total = now, total + len(last)
    return np.vstack(points), np.vstack(made), True


def landmarks(p, faces):
    """{joint: [x, y, z]} of the left half, with chin and crown, in the units of the body."""
    tri = basefit.triangles(faces)
    up, tall = np.eye(3)[2], np.ptp(p[:, 2])
    level = lambda z: [r for r in basefit.outlines(p, tri, np.array([0, 0, z]), up) if len(r) > 5]  # noqa: E731
    legs = lambda z: [r for r in level(z) if 0.0 < (r[:, 0].max() + r[:, 0].min()) / 2 < 0.2 * tall]  # noqa: E731
    over = lambda r: r[:, 0].min() < -1e-3 * tall and r[:, 0].max() > 1e-3 * tall  # noqa: E731
    crotch = _first(
        (z for z in np.linspace(0.62, 0.3, 129) * tall if not any(over(r) for r in level(z))), "胯"
    )

    # The arm, by how far each place is from the finger tips.
    hand = np.flatnonzero((p[:, 0] > 0.12 * tall) & (p[:, 2] > 0.25 * tall))
    tip = hand[np.argmax(p[hand, 0] - 0.6 * p[hand, 2])]
    far = _reach(p, faces, tip)
    # The armpit: the highest place where the arm still has an outline of its own.
    arms = lambda z: [  # noqa: E731
        r
        for r in level(z)
        if r[:, 0].min() > 0.03 * tall and any(over(q) and q[:, 0].max() < r[:, 0].min() for q in level(z))
    ]
    pit = _first((z for z in np.linspace(0.8, 0.6, 101) * tall if arms(z)), "腋下")
    ring = max(arms(pit), key=len)
    pit = np.array([ring[:, 0].min(), ring[np.argmin(ring[:, 0]), 1], pit])
    lines, thick, run, flat = [], [], [], []
    for s in np.arange(0.06, 0.5, 0.006) * tall:
        band = p[(np.abs(far - s) < 0.012 * tall) & (p[:, 0] > 0)]
        if len(band) < 6:
            continue
        at = (band.max(0) + band.min(0)) / 2
        way = basefit._unit(at - lines[-6]) if len(lines) > 5 else basefit._unit(at - p[tip])
        centre, wide, shape = _girth(_nearest(p, tri, at, way), way)
        if len(lines) > 25 and wide > 1.6 * thick[-1]:
            break
        lines.append(centre)
        thick.append(wide)
        run.append(s / tall)
        flat.append(shape)
        if len(lines) > 25 and (centre - pit) @ way > 0:
            break
    lines, thick, run = np.array(lines), np.array(thick), np.array(run)
    # The palm is flat, the wrist nearly round: it is the thinnest place after the palm.
    end = max(
        (i for i in range(len(run)) if run[i] < 0.14 and flat[i] > 2.0),
        default=int(np.argmin(np.abs(run - 0.1))),
    )
    after = (np.arange(len(run)) > end) & (run < run[end] + 0.035)
    w = np.flatnonzero(after)[np.argmin(thick[after])]
    # Once more on a straight way from the palm into the forearm: at a bent wrist the slices above are askew.
    ahead, behind = lines[end], lines[min(w + 7, len(lines) - 1)]
    way = basefit._unit(behind - ahead)
    cuts = [_girth(_nearest(p, tri, ahead + (behind - ahead) * t, way), way) for t in np.linspace(0, 1, 41)]
    wrist = min((c for c in cuts if c[2] < 1.6), key=lambda c: c[1], default=(lines[w],))[0]
    way = basefit._unit(lines[-3] - lines[-14])  # the joint lies in line with the arm, above the armpit
    shoulder = lines[-3] + way * ((pit - lines[-3]) @ way + 0.8 * thick[-3])
    # The joint lies under the skin of the shoulder, half an arm deep, never outside of it.
    for _ in range(40):
        skin = basefit.skin_over(p, tri, shoulder[0], pit[2])
        if shoulder[2] <= skin - 0.45 * thick[-3]:
            break
        shoulder = shoulder - way * 0.05 * thick[-3]
    whole = np.linalg.norm(shoulder - wrist)
    along = (lines - shoulder) @ (wrist - shoulder) / whole**2
    bend = np.linalg.norm(lines - shoulder - along[:, None] * (wrist - shoulder), axis=1)
    mid = (along > 0.45) & (along < 0.62)
    e = np.flatnonzero(mid)[np.argmax(bend[mid])]
    e = e if bend[e] > 0.045 * whole else np.argmin(np.abs(along - 0.54))  # a straight arm shows no elbow
    elbow = lines[e]

    # The leg, by heights.
    z = np.linspace(0.025, 0.97 * crotch / tall, 90) * tall
    rings = [legs(h) for h in z]
    keep = [i for i, r in enumerate(rings) if r]
    z = z[keep]
    leg = [_girth(max(rings[i], key=len), up) for i in keep]
    wide, at = np.array([g[1] for g in leg]), np.array([g[0] for g in leg])
    low = (z > 0.045 * tall) & (z < 0.1 * tall)
    a = np.flatnonzero(low)[np.argmin(wide[low])]
    bulge = np.flatnonzero((z > 0.3 * crotch) & (z < 0.52 * crotch))
    bulge = bulge[np.argmax(wide[bulge])]
    slim = np.flatnonzero((z > z[bulge] + 0.06 * crotch) & (z < 0.66 * crotch))
    k = slim[np.argmin(wide[slim])]
    if wide[k] > 0.995 * min(wide[slim[0]], wide[slim[-1]]):  # no waist at the knee: where it is on people
        k = int(np.argmin(np.abs(z - 0.59 * crotch)))
    hip = at[-1] * [1, 1, 0] + [0, 0, crotch + 0.055 * tall]
    # The neck and the head.
    trunk = lambda h: max((r for r in level(h) if over(r)), key=lambda r: np.ptp(r[:, 0]), default=None)  # noqa: E731
    found = [(h, trunk(h)) for h in np.linspace(shoulder[2] / tall, 0.95, 60) * tall]
    found = [(h, r) for h, r in found if r is not None]
    thin = np.array([np.ptp(r[:, 0]) for _, r in found])
    n = int(np.argmin(thin[: max(3, int(0.7 * len(thin)))]))
    root = next(
        (i for i in range(n, -1, -1) if thin[i] > 1.25 * thin[n]), 0
    )  # the neck ends where the shoulders begin
    centre = lambda r: np.array([0, (r[:, 1].max() + r[:, 1].min()) / 2, r[:, 2].mean()])  # noqa: E731
    # The chin: the lowest place that has most of its height still under the lips; its underside is nearly level, so going
    # up from the neck the outline leaps forward there first.
    fine = np.linspace(found[n][0], found[n][0] + 0.09 * tall, 91)
    out = np.array([r[:, 1].min() if (r := trunk(h)) is not None else np.nan for h in fine])
    leap = out[:-4] - out[4:]
    j = int(np.argmax(leap > 0.45 * np.nanmax(leap))) + 4
    return {
        k: np.round(np.asarray(v, float), 4).tolist()
        for k, v in {
            "neck": centre(found[root][1]), "armpit": pit, "shoulder": shoulder, "elbow": elbow, "wrist": wrist, "tip": p[tip],
            "hip": hip, "knee": at[k], "ankle": at[a], "crotch": [0, 0, crotch], "chin": [0, out[j], fine[j]],
            "crown": [0, 0, p[:, 2].max()],
        }.items()
    }  # fmt: skip


def build(p, faces, joints=None):
    """({ratio: value}, {style ratio: value}, joints): the first hold for people, the second belong to the drawing."""
    j = {k: np.asarray(v, float) for k, v in (joints or landmarks(p, faces)).items()}
    tri = basefit.triangles(faces)
    gap = lambda a, b: float(np.linalg.norm(j[a] - j[b]))  # noqa: E731

    def cut(chain, t):
        a, b = (j[k] for k in (chain[:2] if t <= 1 else chain[1:]))
        at = a + (b - a) * (t if t <= 1 else t - 1)
        way = np.eye(3)[2] if chain[0] == "hip" else basefit._unit(b - a)
        return _girth(_nearest(p, tri, at, way), way)[1:]

    mean = lambda x: x[0]  # noqa: E731
    arm = {t: cut(basefit.ARM, t) for t in (0.55, 0.75, 1.0, 1.25, 1.95)}
    if mean(arm[0.55]) > 1.5 * mean(arm[0.75]):  # the arm hangs close, and that cut went through the chest
        arm[0.55] = arm[0.75]
    leg = {t: cut(LEG, t) for t in (0.4, 0.7, 1.0, 1.3, 1.5, 2.0)}
    fore, shin = gap("elbow", "wrist"), gap("knee", "ankle")
    calf = max(mean(leg[1.3]), mean(leg[1.5]))
    foot = p[(p[:, 0] > 0) & (p[:, 2] < 0.6 * j["ankle"][2])]
    face = float(j["crown"][2] - j["chin"][2])
    lower = p[(p[:, 0] > 0) & (np.linalg.norm(p - j["tip"], axis=1) < 1.02 * gap("wrist", "tip"))]
    way = basefit._unit(j["wrist"] - j["elbow"])
    hand = basefit._unit(j["tip"] - j["wrist"])  # the palm is cut across the hand, before the fingers part
    palm = lower[
        np.abs((lower - j["wrist"]) @ hand - 0.42 * gap("wrist", "tip")) < 0.08 * gap("wrist", "tip")
    ]
    palm = palm - np.outer(palm @ hand, hand)
    broad = np.ptp(palm @ np.linalg.svd(palm - palm.mean(0), full_matrices=False)[2][0])
    people = {
        "elbow / upper arm": mean(arm[1.0]) / mean(arm[0.55]),
        "forearm / elbow": mean(arm[1.25]) / mean(arm[1.0]),
        "wrist / forearm": mean(arm[1.95]) / mean(arm[1.25]),
        "wrist wide / deep": arm[1.95][1],
        "wrist / length of forearm": mean(arm[1.95]) / fore,
        "elbow / length of forearm": mean(arm[1.0]) / fore,
        "forearm / upper arm, length": fore / gap("shoulder", "elbow"),
        "hand / forearm, length": gap("wrist", "tip") / fore,
        "palm / hand, width to length": broad / gap("wrist", "tip"),
        "knee / thigh": mean(leg[1.0]) / mean(leg[0.4]),
        "calf / knee": calf / mean(leg[1.0]),
        "ankle / calf": mean(leg[2.0]) / calf,
        "knee / length of shin": mean(leg[1.0]) / shin,
        "ankle / length of shin": mean(leg[2.0]) / shin,
        "shin / thigh, length": shin / gap("hip", "knee"),
        "foot / shin, length": float(np.ptp(foot[:, 1])) / shin,
        "arm hangs to": (gap("shoulder", "elbow") + fore) / float(j["shoulder"][2] - j["crotch"][2]),
        "wrist / ankle": mean(arm[1.95]) / mean(leg[2.0]),
    }
    down = basefit._unit(j["wrist"] - j["shoulder"])
    style = {
        "heads tall": float(j["crown"][2]) / face,
        "crotch / chin": float(j["crotch"][2] / j["chin"][2]),
        "shoulder / head": 2 * float(j["shoulder"][0]) / face,
        "hand / head": gap("wrist", "tip") / face,
        "angle of the arm": float(np.degrees(np.arccos(-down[2]))),
        "angle at the elbow": float(np.degrees(np.arccos(np.clip(basefit._unit(j["elbow"] - j["shoulder"]) @ way, -1, 1)))),
        "arm turned forward": float(np.degrees(np.arcsin(-down[1]))),
    }  # fmt: skip
    return people, style, {k: v.tolist() for k, v in j.items()}


def lifted(p, faces, joints, angle):
    """(points, joints) of a body with the arms lifted until they stand `angle` degrees from straight down: 90 is a T."""
    p, j = np.asarray(p, float), {k: np.asarray(v, float) for k, v in joints.items()}
    tips = [int(np.argmin(np.linalg.norm(p - j["tip"] * [s, 1, 1], axis=1))) for s in (1, -1)]
    far = np.where(p[:, 0] >= 0, *(_reach(p, faces, t) for t in tips))
    joint = j["shoulder"]
    now = float(np.degrees(np.arccos(-basefit._unit((j["wrist"] - joint) * [1, 0, 1])[2])))
    at, more = joint[[0, 2]], angle - now
    share = pose.shares(p, faces, far, at, j["armpit"][[0, 2]], now)
    out = pose.swing(p, at, more, share)
    moved = {k: v.copy() for k, v in j.items()}
    names = ("elbow", "wrist", "tip")
    full = pose.swing(np.array([j[k] for k in names]), at, more, (np.ones(3), np.ones(3)))
    moved |= dict(zip(names, full, strict=True))
    moved["shoulder"][[0, 2]] = pose.carried(at, more)
    return out, {k: v.tolist() for k, v in moved.items()}


def standing(p, faces):
    """(points, joints, degrees) of a body with its arms in an A; those of a T are let down first. The degrees tell how
    the arms stood."""
    q = pose.filled(p, basefit.triangles(faces))
    angle = pose.slant(q)
    if angle < 70:
        return p, landmarks(p, faces), angle
    shoulder, pit = pose.arm_line(q)
    far = _reach(p, faces, int(np.argmax(p[:, 0])))
    far = np.where(p[:, 0] >= 0, far, _reach(p, faces, int(np.argmin(p[:, 0]))))
    share = pose.shares(p, faces, far, shoulder, pit, angle)
    p = pose.swing(p, shoulder, pose.REST - angle, share)
    return p, landmarks(p, faces), angle


def odd(people, ranges, slack=0.1):
    """{ratio: [value, low, high]} of those outside of what bodies have, give or take `slack`."""
    return {
        k: [round(float(people[k]), 3), *ranges[k]]
        for k in people
        if k in ranges and not ranges[k][0] * (1 - slack) <= people[k] <= ranges[k][1] * (1 + slack)
    }


def card(p, faces, joints):
    """The sizes a tailor takes, in cm, with the tape on the surface."""
    j = {k: np.asarray(v, float) for k, v in joints.items()}
    tri = basefit.triangles(faces)
    guides = {
        "body": [[0, 0, 0], [0, 0, 1]],
        "neck": [[0, float(j["neck"][1]), 0], [0, 0, 1]],
        "arm L": [j["shoulder"].tolist(), basefit._unit(j["wrist"] - j["shoulder"]).tolist()],
        "leg L": [[float(j["knee"][0]), float(j["knee"][1]), 0], [0, 0, 1]],
    }
    guides = tape.bends(p, tri, guides)
    got = tape.measure(p, tri, guides)
    sizes = {**tape.sizes(p, tri, guides, got), "height": got["height"]}
    return {k: round(100 * float(v), 1) for k, v in sizes.items() if np.isfinite(v)}

# SPDX-License-Identifier: GPL-3.0-only
"""Read a finished character and return its body as numbers: ratios and limb sections. No mesh is kept."""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

BONES = {"head": "頭", "neck": "首", "arm": "左腕", "elbow": "左ひじ", "wrist": "左手首", "leg": "左足", "knee": "左ひざ", "ankle": "左足首"}  # fmt: skip
TRUNK = ("上半身", "下半身", "センター", "腰")


class _Reader:
    def __init__(self, data):
        self.data, self.at = data, 0

    def take(self, form):
        out = struct.unpack_from("<" + form, self.data, self.at)
        self.at += struct.calcsize("<" + form)
        return out

    def skip(self, n):
        self.at += n


def read_pmx(path, looks=False):
    """`looks`: also return the UV of each point and the texture of each material.
    Points (x left, y back, z up), skin bone per point, faces, bone positions, faces of each material."""
    r = _Reader(Path(path).read_bytes())
    if r.take("4s")[0] != b"PMX ":
        raise ValueError("不是 PMX 文件")
    r.take("f")
    sizes = r.take(f"{r.take('B')[0]}B")
    utf8, more, vsize, tsize, _, bsize = sizes[:6]
    text = lambda: _text(r, utf8)  # noqa: E731
    for _ in range(4):
        text()
    index = {1: "b", 2: "h", 4: "i"}
    bone = index[bsize]
    count = r.take("i")[0]
    points, owner, uv = np.empty((count, 3)), np.empty(count, int), np.empty((count, 2))
    for i in range(count):
        points[i] = r.take("3f")
        r.skip(12)
        uv[i] = r.take("2f")
        r.skip(16 * more)
        kind = r.take("B")[0]
        if kind == 0:
            owner[i] = r.take(bone)[0]
        elif kind in (1, 3):
            a, b, w = r.take(bone * 2 + "f")
            owner[i] = a if w >= 0.5 else b
            r.skip(36 if kind == 3 else 0)
        elif kind in (2, 4):
            v = r.take(bone * 4 + "4f")
            owner[i] = v[int(np.argmax(v[4:]))]
        else:
            raise ValueError("PMX 顶点格式不认识")
        r.skip(4)
    n = r.take("i")[0]
    faces = np.frombuffer(r.data, {1: "<u1", 2: "<u2", 4: "<i4"}[vsize], n, r.at).astype(int).reshape(-1, 3)
    r.skip(n * vsize)
    images = [text() for _ in range(r.take("i")[0])]
    parts, skins, start = {}, {}, 0
    for _ in range(r.take("i")[0]):
        title = text()
        text()
        r.skip(16 + 12 + 4 + 12 + 1 + 16 + 4)
        which = r.take({1: "b", 2: "h", 4: "i"}[tsize])[0]
        skins[title] = images[which] if 0 <= which < len(images) else ""
        r.skip(tsize + 1)
        r.skip(1 if r.take("B")[0] else tsize)
        text()
        n = r.take("i")[0] // 3
        parts[title] = np.arange(start, start + n)
        start += n
    bones, names = {}, []
    for _ in range(r.take("i")[0]):
        name = text()
        text()
        place = r.take("3f")
        r.skip(bsize + 4)
        flag = r.take("H")[0]
        r.skip(bsize if flag & 1 else 12)
        r.skip(bsize + 4 if flag & 0x300 else 0)
        r.skip(12 if flag & 0x400 else 0)
        r.skip(24 if flag & 0x800 else 0)
        r.skip(4 if flag & 0x2000 else 0)
        if flag & 0x20:
            r.skip(bsize + 8)
            for _ in range(r.take("i")[0]):
                r.skip(bsize)
                r.skip(24 if r.take("B")[0] else 0)
        bones[name] = np.array([place[0], place[2], place[1]])
        names.append(name)
    out = points[:, [0, 2, 1]], np.array(names, object)[owner], faces, bones, parts
    return (*out, uv * [1, -1] + [0, 1], skins) if looks else out


def _text(r, utf8):
    n = r.take("i")[0]
    r.skip(n)
    return r.data[r.at - n : r.at].decode("utf-8" if utf8 else "utf-16-le", "replace")


def _ring(p, faces, centre, axis, near):
    """Where the surface crosses the plane through `centre`, close to it."""
    d = (p - centre) @ axis
    out = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        i, j = faces[:, a], faces[:, b]
        m = d[i] * d[j] < 0
        t = d[i][m] / (d[i][m] - d[j][m])
        out.append(p[i][m] + (p[j][m] - p[i][m]) * t[:, None])
    q = np.vstack(out)
    return q[np.linalg.norm(q - centre, axis=1) < near]


def survey(path, crown=0.0, head_width=0.0):
    """`crown`: height of the skull's top as a share of the figure, if hair or a hat hides it. Head width likewise."""
    p, owner, faces, bones, _ = read_pmx(path)
    if missing := [j for j in BONES.values() if j not in bones]:
        raise ValueError(f"缺骨骼 {missing}，不是标准人形")
    side = 1 if bones[BONES["arm"]][0] > 0 else -1
    p = p * [side, 1, 1]
    at = {k: bones[j] * [side, 1, 1] for k, j in BONES.items()}
    if (
        p[(owner == BONES["ankle"]) | np.char.startswith(owner.astype(str), "左つま")][:, 1].mean()
        > at["ankle"][1]
    ):
        p[:, 1] *= -1  # toes point to -y
        at = {k: v * [1, -1, 1] for k, v in at.items()}
    ground = float(p[:, 2].min())
    names = owner.astype(str)
    has = lambda *parts: np.any([np.char.find(names, s) >= 0 for s in parts], axis=0)  # noqa: E731
    head = names == BONES["head"]
    face = head & (np.abs(p[:, 0]) < 0.02 * p[:, 2].max()) & (p[:, 1] < at["head"][1])
    chin = float(p[face, 2].min())
    top = ground + (float(p[head, 2].max()) - ground) * (crown or 1.0)
    tall = top - chin
    wide = head_width * tall or tall / 1.2

    whole = lambda *who: faces[np.all(np.isin(faces, np.flatnonzero(has(*who))), axis=1)]  # noqa: E731
    trunk, leg, arm = (
        whole(*TRUNK, "左足", "右足", "左ひざ", "右ひざ"),
        whole("左足", "左ひざ", "下半身"),
        whole("左腕", "左ひじ", "左手", "左肩"),
    )
    up = np.array([0.0, 0.0, 1.0])

    def level(tri, z, near=9.0, middle=0.0):
        q = _ring(p, tri, np.array([middle, at["leg"][1], z]), up, near * tall)
        return q if len(q) else np.zeros((1, 3))

    span = lambda q, axis: float(np.ptp(q[:, axis]))  # noqa: E731
    low, high = at["leg"][2], at["arm"][2]
    torso = [(z, span(level(trunk, z), 0)) for z in np.linspace(low, high - 0.1 * tall, 40)]
    waist_z, waist = min(torso[8:30], key=lambda t: t[1])
    hip = max(span(level(trunk, z), 0) for z in np.linspace(low - 0.25 * tall, low + 0.15 * tall, 15))
    chest = span(level(trunk, waist_z + 0.5 * (high - waist_z)), 0)
    inner = [
        (z, level(leg, z, 1.0, at["leg"][0])[:, 0].min()) for z in np.linspace(low - 0.6 * tall, low, 40)
    ]
    crotch = next((z for z, x in inner if x < 0.006 * tall), low - 0.3 * tall)

    def limb(tri, a, b, t):
        axis = (b - a) / np.linalg.norm(b - a)
        c = a + (b - a) * t
        q = _ring(p, tri, c, axis, 0.45 * tall) - c
        flat = np.cross(axis, [0, 1, 0])
        flat /= np.linalg.norm(flat)
        return q @ flat, q[:, 1]

    thick = lambda *k: float(np.ptp(limb(*k)[0]))  # noqa: E731
    hand = p[has("左親指", "左人指", "左中指", "左薬指", "左小指", "左手首")]
    tip = float(np.linalg.norm(hand - at["wrist"], axis=1).max())
    reach = np.linalg.norm(at["elbow"] - at["arm"]) + np.linalg.norm(at["wrist"] - at["elbow"]) + tip
    throat = [span(level(whole("首"), z), 0) for z in np.linspace(at["neck"][2], at["head"][2], 9)[1:-1]]
    neck = min((w for w in throat if w > 0), default=0.0)
    ratios = {
        "heads": (top - ground) / tall,
        "legs": (crotch - ground) / (chin - ground),
        "shoulder": 2 * at["arm"][0] / wide,
        "chest": chest / wide,
        "waist": waist / wide,
        "hip": hip / wide,
        "arm": reach / wide,
        "upper_arm": thick(arm, at["arm"], at["elbow"], 0.5) / wide,
        "thigh": thick(leg, at["leg"], at["knee"], 0.4) / wide,
        "calf": thick(leg, at["knee"], at["ankle"], 0.3) / wide,
        "neck": neck / wide,
        "hand": tip / wide,
    }
    stations = []
    for z, a, b, t in [(0.42, "knee", "ankle", 0.97), (0.62, "knee", "ankle", 0.75), (0.82, "knee", "ankle", 0.5), (0.98, "knee", "ankle", 0.32),
                       (1.12, "knee", "ankle", 0.14), (1.28, "leg", "knee", 0.99), (1.5, "leg", "knee", 0.78), (1.75, "leg", "knee", 0.52), (2.0, "leg", "knee", 0.3)]:  # fmt: skip
        x, y = limb(leg, at[a], at[b], t)
        x = x if x.max() > 0 else -x
        stations.append([z, *(round(float(v) / wide, 3) for v in (x.min(), x.max(), y.min(), y.max()))])
    return {"ratios": {k: round(float(v), 3) for k, v in ratios.items()}, "leg": stations, "points": len(p), "triangles": len(faces)}  # fmt: skip

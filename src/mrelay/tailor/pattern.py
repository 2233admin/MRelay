# SPDX-License-Identifier: GPL-3.0-only
"""The pattern of a garment as data: flat pieces with named edges, their seams, and a printed sheet.

A pattern is JSON, in metres:

    pieces  name -> {"shape": {...}, "cloth": name, "place": {...}, "lines": {...}}.
            A name ending in "*" is a left and a right piece.
    seams   [["Piece.edge", "Other.edge[0.2:0.8]"], ...]. The longer edge is gathered into the shorter one.
    stages  [[names], ...]: the first is drawn onto the figure, the later ones hang loose
            and the solve pulls them shut.
    cloths  name -> {"density", "young", "bend", "friction", "strain", "color"}

Every outline runs counter-clockwise. No bpy here.
"""

from __future__ import annotations

import colorsys
import math
import re

import numpy as np

CLOTH = {
    "density": 1.0,
    "young": 2500.0,
    "bend": 0.25,
    "friction": 0.25,
    "strain": 6.0,
    "color": [0.8, 0.8, 0.8],
}
_REF = re.compile(r"(?P<piece>.+)\.(?P<edge>[^.\[\]]+)(?:\[(?P<a>[\d.]+):(?P<b>[\d.]+)\])?")
_FIELDS = {"mesh", "pieces", "seams", "stages", "cloths", "frames", "source"}


def bezier(points, n=40):
    """A straight line through two points, a cubic through four."""
    p = np.asarray(points, float)
    t = np.linspace(0, 1, n)[:, None]
    if len(p) == 2:
        return p[0] + (p[1] - p[0]) * t
    if len(p) == 4:
        return (1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t * t * p[2] + t**3 * p[3]
    raise ValueError("一段曲线要 2 个点（直线）或 4 个点（贝塞尔）")


def length(curve):
    return float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum())


def outline(edges):
    """{"name": [[x, y], ...] or [segment, segment, ...]}; the edges follow one another and close."""
    out = []
    for name, segments in edges.items():
        segments = segments if isinstance(segments[0][0], (list, tuple)) else [segments]
        parts = [bezier(s) for s in segments]
        out.append((name, np.vstack([parts[0]] + [p[1:] for p in parts[1:]])))
    return out


def strip(long, high, top=None):
    a, b = long / 2, (top or long) / 2
    return outline({
        "bottom": [[-a, 0], [a, 0]], "end 1": [[a, 0], [b, high]], "top": [[b, high], [-b, high]],
        "end 2": [[-b, high], [-a, 0]],
    })  # fmt: skip


def sector(inner, high, sweep):
    """Part of a ring whose inner edge is `inner` long: a flared skirt, a cape, a turned-down collar."""
    a = math.radians(sweep) / 2
    r = inner / (2 * a)

    def arc(q, x, y):
        t = np.linspace(x, y, 160)
        return np.c_[q * np.sin(t), -q * np.cos(t)]

    o, i = arc(r + high, -a, a), arc(r, a, -a)
    return [("hem", o), ("end 1", bezier([o[-1], i[0]])), ("waist", i), ("end 2", bezier([i[-1], o[0]]))]


SHAPES = {"edges": outline, "strip": strip, "sector": sector}


def mirrored(edges):
    return [(n, (c * (-1, 1))[::-1]) for n, c in reversed(edges)]


class Pattern:
    def __init__(self, data):
        if not isinstance(data, dict) or not data.get("pieces"):
            raise ValueError('版图是 JSON 对象，至少有 "pieces"')
        if set(data) - _FIELDS:
            raise ValueError(f"不认识的字段：{sorted(set(data) - _FIELDS)}；可用 {sorted(_FIELDS)}")
        self.mesh = float(data.get("mesh", 0.013))
        self.frames = int(data.get("frames", 70))
        if not 0.003 <= self.mesh <= 0.1 or not 10 <= self.frames <= 1000:
            raise ValueError("mesh 要在 0.003 到 0.1 之间，frames 要在 10 到 1000 之间")
        self.cloths = {n: {**CLOTH, **c} for n, c in data.get("cloths", {}).items()} or {"cloth": dict(CLOTH)}
        self.outline, self.info, self.lines, self.flipped = {}, {}, {}, set()
        for name, piece in data["pieces"].items():
            shape = dict(piece["shape"])
            kind = shape.pop("kind", "edges")
            if kind not in SHAPES:
                raise ValueError(f"{name}：没有 {kind} 这种形状，可用 {sorted(SHAPES)}")
            edges = SHAPES[kind](shape["edges"]) if kind == "edges" else SHAPES[kind](**shape)
            self._closed(name, edges)
            if piece.get("cloth", next(iter(self.cloths))) not in self.cloths:
                raise ValueError(f"{name}：没有 {piece['cloth']} 这种布")
            lines = outline(piece.get("lines", {}))
            if {n for n, _ in lines} & {n for n, _ in edges}:
                raise ValueError(f"{name}：里面的线和外边重名")
            for one, side in self._sides(name):
                self.lines[one] = mirrored(lines) if side == "R" else lines
                self.outline[one] = mirrored(edges) if side == "R" else edges
                self.info[one] = _swap({"cloth": next(iter(self.cloths)), **piece}, side)
                if side == "R":
                    self.flipped.add(one)
        self.seams = []
        for pair in data.get("seams", []):
            for side in "LR" if "*" in "".join(pair) else " ":
                self.seams.append(tuple(self.ref(end.replace("*", side)) for end in pair))
        given = [[one for n in stage for one, _ in self._sides(n)] for stage in data.get("stages", [])]
        self.stages = given or [list(self.outline)]
        flat = [n for stage in self.stages for n in stage]
        if sorted(flat) != sorted(self.outline):
            twice = {n for n in flat if flat.count(n) > 1}
            wrong = sorted(set(flat) ^ set(self.outline) | twice)
            raise ValueError(f"stages 要把每块板片正好放一次，问题在：{wrong}")

    @staticmethod
    def _sides(name):
        return [(name[:-1] + s, s) for s in "LR"] if name.endswith("*") else [(name, "")]

    @staticmethod
    def _closed(name, edges):
        for (a, c), (b, d) in zip(edges, edges[1:] + edges[:1], strict=True):
            if np.linalg.norm(c[-1] - d[0]) > 1e-6:
                raise ValueError(f"{name}：边 {a} 的终点没有接上边 {b} 的起点")
        ring = np.vstack([c[:-1] for _, c in edges])
        x, y = ring.T
        if (x * np.roll(y, -1) - y * np.roll(x, -1)).sum() <= 0:
            raise ValueError(f"{name}：外轮廓要逆时针走")

    def ref(self, text):
        """ "Piece.edge[a:b]" -> (piece, edge, a, b); shares are counted on the left piece."""
        m = _REF.fullmatch(text)
        if not m or m["piece"] not in self.outline or m["edge"] not in self._all(m["piece"]):
            raise ValueError(f"缝线写的 {text} 找不到；写成 板片名.边名 或 板片名.边名[0.2:0.8]")
        a, b = float(m["a"] or 0), float(m["b"] or 1)
        if not 0 <= a < b <= 1:
            raise ValueError(f"{text}：范围要在 0 到 1 之间，前小后大")
        return (m["piece"], m["edge"], *((1 - b, 1 - a) if m["piece"] in self.flipped else (a, b)))

    def edge(self, piece, edge):
        return self._all(piece)[edge]

    def _all(self, piece):
        return dict(self.outline[piece] + self.lines[piece])

    def seam_lengths(self):
        return [tuple(length(self.edge(p, e)) * (b - a) for p, e, a, b in seam) for seam in self.seams]

    def warnings(self, most=4.0):
        """What a tailor would query before cutting."""
        said = []
        for (a, b), (x, y) in zip(self.seams, self.seam_lengths(), strict=True):
            if max(x, y) > most * min(x, y):
                said.append(
                    f"{a[0]}.{a[1]} {x * 100:.1f} 厘米缝到 "
                    f"{b[0]}.{b[1]} {y * 100:.1f} 厘米，相差超过 {most:g} 倍"
                )
        sewn = {end[0] for seam in self.seams for end in seam}
        said += [f"{n} 没有缝到任何东西" for n in self.outline if n not in sewn and len(self.outline) > 1]
        return said


def _swap(value, side):
    """The right-hand piece's placing: every "*" becomes its side."""
    if isinstance(value, dict):
        return {k: -v if side == "R" and k == "x" else _swap(v, side) for k, v in value.items()}
    if isinstance(value, list):
        return [_swap(v, side) for v in value]
    return value.replace("*", side) if isinstance(value, str) and side else value


def sheet(pattern, scale=1400, wide=1950):
    """The pattern sheet as SVG at one scale: edges that are sewn together share a colour."""
    colour = {}
    for k, (a, b) in enumerate(pattern.seams):
        c = "#" + "".join(f"{int(255 * v):02x}" for v in colorsys.hsv_to_rgb(k * 0.618 % 1, 0.85, 0.75))
        colour.setdefault(a[:2], c)
        colour.setdefault(b[:2], c)
    x, y, row, out = 30.0, 60.0, 0.0, []
    for name, edges in pattern.outline.items():
        if name in pattern.flipped:
            continue
        ring = np.vstack([c for _, c in edges])
        low, high = ring.min(0), ring.max(0)
        w, h = (high - low) * scale
        if x + w > wide and x > 30:
            x, y, row = 30.0, y + row + 60, 0.0

        def put(curve, x=x, y=y, low=low, high=high):
            return " ".join(
                f"{x + (p[0] - low[0]) * scale:.1f},{y + (high[1] - p[1]) * scale:.1f}" for p in curve
            )

        rgb = [
            round(255 * min(1, v) ** (1 / 2.2)) for v in pattern.cloths[pattern.info[name]["cloth"]]["color"]
        ]
        out.append(
            f'<polygon fill="rgb({rgb[0]},{rgb[1]},{rgb[2]})" fill-opacity=".35" points="{put(ring)}"/>'
        )
        for edge, curve in edges + pattern.lines[name]:
            c = colour.get((name, edge))
            out.append(
                f'<polyline fill="none" stroke="{c or "#222"}" stroke-width="{4 if c else 2}" '
                f'points="{put(curve)}"/>'
            )
        label = name.replace("<", "").replace("&", "")
        pair = " x2" if name[:-1] + "R" in pattern.flipped else ""
        out.append(
            f'<text x="{x:.0f}" y="{y - 10:.0f}" font-family="sans-serif" font-size="20">'
            f"{label}{pair}  {w / scale * 100:.0f}x{h / scale * 100:.0f} cm</text>"
        )
        wide = max(wide, x + w + 30)
        x, row = x + max(w, 13 * len(label) + 120) + 50, max(row, h)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{wide:.0f}" '
        f'viewBox="0 0 {wide:.0f} {y + row + 30:.0f}">'
        '<rect width="100%" height="100%" fill="white"/>' + "".join(out) + "</svg>"
    )

# SPDX-License-Identifier: GPL-3.0-only
"""The pattern of a garment as data: flat pieces with named edges, their seams, and a printed sheet.

A pattern is JSON, in metres:

    pieces  name -> {"shape": {...}, "cloth": name, "place": {...}, "lines": {...},
            "hold": [edges that stay on the body, as a waistband does]}.
            A name ending in "*" is a left and a right piece.
    seams   [["Piece.edge", "Other.edge[0.2:0.8]"], ...]. The longer edge is gathered into the shorter one.
    stages  [[names], ...]: the first is drawn onto the figure, the later ones hang loose
            and the solve pulls them shut.
    frills  name -> {"on": ["Skirt.hem", ...], "ratio": 1.8, "high": 0.06, "cloth", "closed": false,
            "waves", "flare", "gap", "mesh"}
            A gathered strip along those edges: its piece, seams and place are worked out here.
    tacks   [["Bow", [x, y], "Waistband"], ...]: a spot of one piece held on the piece under it
    trims   [...] what is put on after the solve, see finish.py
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
_FIELDS = {"mesh", "pieces", "seams", "stages", "cloths", "seconds", "source", "frills", "tacks", "trims"}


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
        self.seconds = float(data.get("seconds", 10))
        if not 0.003 <= self.mesh <= 0.1 or not 2 <= self.seconds <= 60:
            raise ValueError("mesh 要在 0.003 到 0.1 之间，seconds 要在 2 到 60 之间")
        self.cloths = {n: {**CLOTH, **c} for n, c in data.get("cloths", {}).items()} or {"cloth": dict(CLOTH)}
        self.outline, self.info, self.lines, self.flipped = {}, {}, {}, set()
        self.trims = data.get("trims", [])
        data = _frilled(data)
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
                wrong = set(piece.get("hold", [])) - {n for n, _ in [*edges, *lines]}
                if wrong:
                    raise ValueError(f"{name}：hold 里的边 {sorted(wrong)} 找不到")
                self.info[one] = _swap({"cloth": next(iter(self.cloths)), **piece}, side)
                if side == "R":
                    self.flipped.add(one)
        self.seams = []
        for pair in data.get("seams", []):
            for side in "LR" if "*" in "".join(pair) else " ":
                self.seams.append(tuple(self.ref(end.replace("*", side)) for end in pair))
        self.tacks = []
        for upper, at, under in data.get("tacks", []):
            for one, side in self._sides(upper):
                other = under.replace("*", side)
                if one not in self.outline or other not in self.outline:
                    raise ValueError(f"tacks 里的 {upper} 或 {under} 找不到")
                self.tacks.append((one, (-at[0] if side == "R" else at[0], at[1]), other))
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


def _frilled(data):
    """The pattern with every frill written out as a piece, its seams and a stage of its own."""
    frills = data.get("frills")
    if not frills:
        return data
    data = {**data, "pieces": dict(data["pieces"]), "seams": list(data.get("seams", []))}
    stages = [list(s) for s in data.get("stages", [])] or [list(data["pieces"])]
    known = {"on", "ratio", "high", "cloth", "waves", "flare", "gap", "mesh", "after", "closed"}
    for name, f in frills.items():
        if set(f) - known:
            raise ValueError(f"花边 {name} 不认识的字段：{sorted(set(f) - known)}；可用 {sorted(known)}")
        if name in data["pieces"]:
            raise ValueError(f"花边 {name} 和板片重名")
        longs = []
        for text in f["on"]:
            m = _REF.fullmatch(text)
            host = m and data["pieces"].get(m["piece"])
            if not host:
                raise ValueError(f"花边 {name} 要缝的 {text} 找不到")
            curve = _edges(host).get(m["edge"]) or _edges(host).get(m["edge"].replace("*", "L"))
            if curve is None:
                raise ValueError(f"花边 {name} 要缝的 {text} 找不到")
            if m["a"]:
                raise ValueError(f"花边 {name}：{text} 不能只取一段，把那条边拆成两条")
            longs.append(length(np.array(curve)))
        whole, ratio, high = sum(longs), float(f.get("ratio", 1.8)), float(f.get("high", 0.05))
        if not 1.05 <= ratio <= 4:
            raise ValueError(f"花边 {name} 的 ratio 要在 1.05 到 4 之间")
        closed = bool(f.get("closed"))
        waves = int(f.get("waves") or max(3, round(whole / (0.9 * high))))
        piece = {"shape": {"kind": "strip", "long": whole * ratio, "high": high}}
        piece["place"] = {"kind": "follow", "edges": f["on"], "waves": waves}
        piece["place"].update({k: f[k] for k in ("flare", "gap") if k in f})
        piece.update({k: f[k] for k in ("cloth", "mesh") if k in f})
        data["pieces"][name] = piece
        at = 0.0
        for text, one in zip(f["on"], longs, strict=True):
            end = 1.0 if text == f["on"][-1] else at + one / whole
            data["seams"].append([f"{name}.bottom[{at:.6f}:{end:.6f}]", text])
            at = end
        if closed:
            data["seams"].append([f"{name}.end 1", f"{name}.end 2"])
        hosts = [_REF.fullmatch(t)["piece"] for t in f["on"]] + ([f["after"]] if "after" in f else [])
        k = max(i for i, stage in enumerate(stages) for n in stage if n in hosts)
        stages.insert(k + 1, [name])
    data["stages"] = stages
    return data


def _edges(piece):
    shape = dict(piece["shape"])
    kind = shape.pop("kind", "edges")
    return {
        n: c.tolist() for n, c in (SHAPES[kind](shape["edges"]) if kind == "edges" else SHAPES[kind](**shape))
    }


def _swap(value, side):
    """The right-hand piece's placing: every "*" becomes its side."""
    if isinstance(value, dict):
        return {k: -v if side == "R" and k == "x" else _swap(v, side) for k, v in value.items()}
    if isinstance(value, list):
        return [_swap(v, side) for v in value]
    return value.replace("*", side) if isinstance(value, str) and side else value


def share(run, a, b, mirrored=False):
    """The part of a run of vertices from a to b, 0 to 1 along it; at least one edge. A right piece is counted
    from the other end, like its left one, so that both get the same number of cells."""
    if mirrored:
        return share(list(run)[::-1], 1 - b, 1 - a)[::-1]
    r = [int(k) for k in run]
    n = len(r) - 1
    first = min(round(round(a * n, 6)), n - 1)
    return r[first : max(round(round(b * n, 6)), first + 1) + 1]


def sheet(pattern, scale=1400, wide=1950):
    """The pattern sheet as SVG at one scale: edges that are sewn together share a colour."""
    colour, root = {}, {}

    def top(edge):
        while root.setdefault(edge, edge) != edge:
            edge = root[edge]
        return edge

    for a, b in pattern.seams:  # edges that share a partner are one family
        root[top(b[:2])] = top(a[:2])
    for k, edge in enumerate(dict.fromkeys(top(a[:2]) for a, _ in pattern.seams)):
        c = "#" + "".join(f"{int(255 * v):02x}" for v in colorsys.hsv_to_rgb(k * 0.618 % 1, 0.85, 0.75))
        colour[edge] = c
    colour = {edge: colour[top(edge)] for edge in list(root)}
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

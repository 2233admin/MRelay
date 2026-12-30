# SPDX-License-Identifier: GPL-3.0-only
"""The pattern of a garment as data: flat pieces with named edges, their seams, and a printed sheet.

A pattern is JSON, in metres:

    pieces  name -> {"shape": {...}, "cloth": name, "place": {...}, "lines": {...},
            "allowance": {edge: metres, for tailor.paper}, "hold": [edges pinned to the body, as a
            waistband is, until a later layer holds it], "fused": true (a firm lining: collar, cuff, placket),
            "press": {"a line": 170} (folded there with the iron)}.
            A name ending in "*" is a left and a right piece.
    seams   [["Piece.edge", "Other.edge[0.2:0.8]"], ...]. The longer edge is gathered into the shorter one.
            A third entry {"fold": 170} folds the first piece over the second, as a collar over its stand.
    stages  [[names], ...]: the first is drawn onto the figure, the later ones hang loose
            and the solve pulls them shut.
    frills  name -> {"on": ["Skirt.hem", ...], "ratio": 1.8, "high": 0.06, "cloth", "closed": false,
            "waves", "flare", "gap", "mesh"}
            A gathered strip along those edges: its piece, seams and place are worked out here.
    bows    name -> {"wide", "high", "knot", "on", "side", "z", "tails", ...}: see bow.py
    size, draft   the measurements and the pattern maker's steps, see draft.py: they write pieces and seams
    tacks   [["Bow", [x, y], "Waistband"], ...]: a spot of one piece held on the piece under it
    layers  [["Skirt *"], ["Apron", "Bow"], ...]: what goes on once the rest hangs still, layer by layer, as
            one drapes by hand; whatever is not named goes on first. A ruffle comes with what it is sewn to
            and a bow with its knot, unless named.
    refs    {"Bow": "https://..."}: where it was read how the part is really made, see norms.py
    trims   [...] what is put on after the solve, see finish.py
    cloths  name -> {"density", "young", "bend", "friction", "strain", "color", "thread", "twill"}

Every outline runs counter-clockwise. No bpy here.
"""

from __future__ import annotations

import colorsys
import copy
import math
import re
from itertools import pairwise

import numpy as np

from . import blocks, bow, draft
from .curve import bezier, length

CLOTH = {
    "density": 1.0,
    "young": 2500.0,
    "bend": 0.25,
    "friction": 0.25,
    "strain": 6.0,
    "thread": 0.4,  # mm, only seen; 0 for a smooth sheet
    "twill": False,
    "fine": {},  # what tailor.refine changes of these
    "color": [0.8, 0.8, 0.8],
}
_REF = re.compile(r"(?P<piece>.+)\.(?P<edge>[^.\[\]]+)(?:\[(?P<a>[\d.]+):(?P<b>[\d.]+)\])?")
_FIELDS = {
    "mesh",
    "pieces",
    "seams",
    "stages",
    "cloths",
    "seconds",
    "source",
    "frills",
    "tacks",
    "trims",
    "bows",
}
_FIELDS |= {"size", "draft", "refs", "layers"}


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


def drawn(edges):
    """Edges written as points, as a draft leaves them."""
    return [(n, np.asarray(c, float)) for n, c in edges.items()]


SHAPES = {"edges": outline, "strip": strip, "sector": sector, "leaf": blocks.leaf, "drawn": drawn}


def mirrored(edges):
    return [(n, (c * (-1, 1))[::-1]) for n, c in reversed(edges)]


class Pattern:
    def __init__(self, data):
        if not isinstance(data, dict) or not (data.get("pieces") or data.get("draft")):
            raise ValueError('版图是 JSON 对象，至少有 "pieces" 或 "draft"')
        if set(data) - _FIELDS:
            raise ValueError(f"不认识的字段：{sorted(set(data) - _FIELDS)}；可用 {sorted(_FIELDS)}")
        self.mesh = float(data.get("mesh", 0.013))
        self.seconds = float(data.get("seconds", 10))
        if not 0.003 <= self.mesh <= 0.1 or not 2 <= self.seconds <= 60:
            raise ValueError("mesh 要在 0.003 到 0.1 之间，seconds 要在 2 到 60 之间")
        self.cloths = {n: {**CLOTH, **c} for n, c in data.get("cloths", {}).items()} or {"cloth": dict(CLOTH)}
        self.outline, self.info, self.lines, self.flipped = {}, {}, {}, set()
        self.trims, self.data = data.get("trims", []), data
        data, self.chains = draft.resolve(data)
        data = _frilled(bow.written(data), self.chains)
        for name, piece in data["pieces"].items():
            shape = dict(piece["shape"])
            kind = shape.pop("kind", "edges")
            if kind not in SHAPES:
                raise ValueError(f"{name}：没有 {kind} 这种形状，可用 {sorted(SHAPES)}")
            edges = SHAPES[kind](**shape)
            self._closed(name, edges)
            if piece.get("cloth", next(iter(self.cloths))) not in self.cloths:
                raise ValueError(f"{name}：没有 {piece['cloth']} 这种布")
            lines = outline(piece.get("lines", {}))
            if {n for n, _ in lines} & {n for n, _ in edges}:
                raise ValueError(f"{name}：里面的线和外边重名")
            for one, side in self._sides(name):
                self.lines[one] = mirrored(lines) if side == "R" else lines
                self.outline[one] = mirrored(edges) if side == "R" else edges
                hold = [
                    r.rpartition(".")[2]
                    for e in piece.get("hold", [])
                    for r in self.chains.get(f"{name}.{e}", [e])
                ]
                piece = {**piece, "hold": hold}
                wrong = set(hold) - {n for n, _ in [*edges, *lines]}
                if wrong:
                    raise ValueError(f"{name}：hold 里的边 {sorted(wrong)} 找不到")
                self.info[one] = _swap({"cloth": next(iter(self.cloths)), **piece}, side)
                if side == "R":
                    self.flipped.add(one)
        self.seams = []
        for info in self.info.values():
            if info.pop(
                "fused", False
            ):  # a firm lining ironed on: thicker, and far harder to bend than to stretch
                c, name = self.cloths[info["cloth"]], info["cloth"] + " fused"
                firm = {"density": c["density"] * 1.4, "young": max(2 * c["young"], 6000.0)}
                self.cloths[name] = {**c, **firm, "bend": max(6 * c["bend"], 30.0)}
                info["cloth"] = name
        self.against = {}  # by seam: whether its two edges run towards each other, where that is known
        self.folds = {}  # by seam: the angle in degrees it is pressed to, a collar over its stand
        for one, two, *how in data.get("seams", []):
            angle = float((how[0] if how else {}).get("fold", 0))
            for side in "LR" if "*" in one + two else " ":
                first = len(self.seams)
                self.seams += self._sewn(self.ends(one, side), self.ends(two, side))
                self.folds |= {k: angle for k in range(first, len(self.seams)) if angle}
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
        self.layer, self.whole = self._layers(data), self

    def _layers(self, data):
        """{piece: the layer it goes on with}, the first being 0."""
        named = {}
        for k, names in enumerate(data.get("layers", []), 1):
            for n in names:
                ones = [one for one, _ in self._sides(n)]
                if not set(ones) <= set(self.outline):
                    raise ValueError(f"layers 里的 {n} 不是板片")
                named |= dict.fromkeys(ones, k)
        out = {n: named.get(n, 0) for n in self.outline}
        for bow_ in data.get("bows") or {}:
            for n in out:
                if n.startswith(f"{bow_} ") and n not in named:
                    out[n] = out[bow_]
        for a, b in self.seams:  # a ruffle, wherever the seam names it
            for one, host in ((a[0], b[0]), (b[0], a[0])):
                if one not in named and self.info[one].get("place", {}).get("kind") == "follow":
                    out[one] = max(out[one], out[host])
        return out

    def upto(self, layer):
        """The pattern as far as this layer: what is not on yet is left out, with its seams."""
        part = copy.copy(self)
        keep = {n for n, k in self.layer.items() if k <= layer}
        for name in ("outline", "info", "lines"):
            setattr(part, name, {n: v for n, v in getattr(self, name).items() if n in keep})
        kept = [k for k, (a, b) in enumerate(self.seams) if a[0] in keep and b[0] in keep]
        part.seams = [self.seams[k] for k in kept]
        part.folds = {i: self.folds[k] for i, k in enumerate(kept) if k in self.folds}
        part.against = {i: self.against[k] for i, k in enumerate(kept) if k in self.against}
        part.tacks = [t for t in self.tacks if t[0] in keep and t[2] in keep]
        part.stages = [s for s in ([n for n in stage if n in keep] for stage in self.stages) if s]
        return part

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

    def ends(self, text, side=" "):
        """The stretches of cloth edge a seam's end consists of, one after another as the outline runs."""
        whole = _REF.fullmatch(text)
        named = f"{whole['piece']}.{whole['edge']}".replace("*", side) if whole else text
        if named not in self.chains:
            return [self.ref(text.replace("*", side))]
        refs = [(*r.rsplit(".", 1), 0.0, 1.0) for r in self.chains[named]]
        a, b = float(whole["a"] or 0), float(whole["b"] or 1)
        if side == "R" and "*" in text:  # shares are counted on the left piece
            a, b = 1 - b, 1 - a
        sizes = [length(self.edge(p, e)) for p, e, *_ in refs]
        out, at = [], 0.0
        for (p, e, *_), size in zip(refs, sizes, strict=True):
            low, high = max(a * sum(sizes) - at, 0) / size, min((b * sum(sizes) - at) / size, 1)
            if high - low > 0.01:
                out.append((p, e, low, high))
            at += size
        return out

    def _sewn(self, one, two):
        """Two chains of edges sewn along each other: a seam for every stretch without a corner."""
        if len(one) == len(two) == 1:
            return [(one[0], two[0])]  # which way round, the scene decides: a tie or a loop may be turned

        def way(end):
            p, q = self.edge(*end[0][:2])[0], self.edge(*end[-1][:2])[-1]
            way = (q - p) / max(np.linalg.norm(q - p), 1e-9)
            return way * (0, 1) if abs(way[1]) > 0.4 else way  # up is up on every piece, sideways turns

        if way(one) @ way(two) < 0:  # they run towards each other, as neighbours on the table do
            two = two[::-1]
            back = True
        else:
            back = False

        def marks(end):
            size = [length(self.edge(p, e)) * (b - a) for p, e, a, b in end]
            return np.r_[0, np.cumsum(size)] / sum(size)

        m, n = marks(one), marks(two)
        for k, v in enumerate(n):
            near = int(np.abs(m - v).argmin())
            if abs(m[near] - v) < 0.02:
                n[k] = m[near]
        cuts = np.unique(np.r_[m, n])

        def part(end, at, low, high, turned):
            k = min(max(int(np.searchsorted(at, (low + high) / 2)) - 1, 0), len(end) - 1)
            p, e, a, b = end[k]
            s, t = ((v - at[k]) / (at[k + 1] - at[k]) for v in (low, high))
            if turned:
                s, t = 1 - t, 1 - s
            return (p, e, a + s * (b - a), a + t * (b - a))

        pairs = [(part(one, m, x, y, False), part(two, n, x, y, back)) for x, y in pairwise(cuts)]
        first = len(self.seams)
        self.against |= {first + k: back for k in range(len(pairs))}
        return pairs

    def places(self, detail=1.0):
        """Where the points lie on every sewn edge: {piece: {edge: shares}}. Edges of one length are cut into
        the same cells, and seams begin and end on points, so the solver can make one cloth of the two."""
        if self.whole is not self:  # a layer more must not move the points of what hangs already
            return self.whole.places(detail)
        h = {n: float(i.get("mesh", self.mesh)) * detail for n, i in self.info.items()}
        inside = {(n, e) for n, lines in self.lines.items() for e, _ in lines}
        taken = {}
        for ends, sizes in zip(self.seams, self.seam_lengths(), strict=True):
            if any(end[:2] in inside for end in ends):
                continue
            low = [2 if b - a > 0.99 else 1 for *_, a, b in ends]
            cells = [max(k, round(size / h[end[0]])) for k, size, end in zip(low, sizes, ends, strict=True)]
            if abs(sizes[0] - sizes[1]) <= 0.09 * max(sizes):
                cells = [max(cells)] * 2
                for *edge, a, b in ends:  # an edge sewn twice in one place keeps the first count
                    same = [n for x, y, n in taken.get(tuple(edge), []) if abs(x - a) + abs(y - b) < 1e-3]
                    cells = [same[0]] * 2 if same else cells
            for (*edge, a, b), n in zip(ends, cells, strict=True):
                held = taken.setdefault(tuple(edge), [])
                if all(b <= x + 1e-3 or a >= y - 1e-3 for x, y, _ in held):
                    held.append((a, b, n))
        out = {}
        for (piece, edge), held in taken.items():
            at, size = [0.0], length(self.edge(piece, edge))
            for a, b, n in [*sorted(held), (1.0, 1.0, 0)]:
                if a - at[-1] > 1e-3:
                    free = max(1, round((a - at[-1]) * size / h[piece]))
                    at += np.linspace(at[-1], a, free + 1)[1:].tolist()
                at += np.linspace(at[-1], b, n + 1)[1:].tolist()
            at[-1] = 1.0
            if len(at) > 2:
                out.setdefault(piece, {})[edge] = at
        return out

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


def _frilled(data, chains):
    """The pattern with every frill written out as a piece, its seams and a stage of its own."""
    frills = data.get("frills")
    if not frills:
        return data
    data = {**data, "pieces": dict(data["pieces"]), "seams": list(data.get("seams", []))}
    stages = [list(s) for s in data.get("stages", [])] or [list(data["pieces"])]
    known = {"on", "ratio", "high", "cloth", "waves", "flare", "gap", "mesh", "after", "closed"}
    each = {}
    for name, f in frills.items():
        if "*" in name and any(_plain(t).replace("*", "L") in chains for t in f["on"]):
            for side in "LR":  # an edge of a drafted piece may have come to lie on a piece cut on the fold
                each[name.replace("*", side)] = {**_swap(f, side), "side": side}
        else:
            each[name] = f
    for name, f in each.items():
        side = f.pop("side", "") if "side" in f else ""
        f = {**f, "on": [r for t in f["on"] for r in _stretches(t, side, chains, data["pieces"])]}
        if set(f) - known:
            raise ValueError(f"花边 {name} 不认识的字段：{sorted(set(f) - known)}；可用 {sorted(known)}")
        if name in data["pieces"]:
            raise ValueError(f"花边 {name} 和板片重名")
        longs = []
        for text in f["on"]:
            m = _REF.fullmatch(text)
            host = m and data["pieces"].get(_star(m["piece"], data["pieces"]))
            if not host:
                raise ValueError(f"花边 {name} 要缝的 {text} 找不到")
            curve = _edges(host).get(m["edge"]) or _edges(host).get(m["edge"].replace("*", "L"))
            if curve is None:
                raise ValueError(f"花边 {name} 要缝的 {text} 找不到")
            longs.append(length(np.array(curve)) * (float(m["b"] or 1) - float(m["a"] or 0)))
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
        hosts = [_star(_REF.fullmatch(t)["piece"], data["pieces"]) for t in f["on"]] + (
            [f["after"]] if "after" in f else []
        )
        k = max(i for i, stage in enumerate(stages) for n in stage if n in hosts)
        stages.insert(k + 1, [name])
    data["stages"] = stages
    return data


def _star(piece, pieces):
    """What the piece is called in the pattern: one of a pair is written with a *."""
    return piece if piece in pieces else re.sub(r" [LR]$", " *", piece)


def _plain(text):
    return text.partition("[")[0]


def _stretches(text, side, chains, pieces):
    """The edges, or parts of them, on which a drafted edge has come to lie. Shares count on the left."""
    m = _REF.fullmatch(text)
    found = chains.get(_plain(text))
    if not found or not m:
        return [text]
    a, b = float(m["a"] or 0), float(m["b"] or 1)
    if side == "R":
        a, b = 1 - b, 1 - a

    def long(ref):
        piece, _, edge = ref.rpartition(".")
        long = length(np.array(_edges(pieces[_star(piece, pieces)])[edge]))
        return long, piece not in pieces and piece.endswith(" R")

    sizes = [long(ref) for ref in found]
    whole, at, out = sum(size for size, _ in sizes), 0.0, []
    for ref, (size, turned) in zip(found, sizes, strict=True):
        low, high = max(a * whole - at, 0) / size, min((b * whole - at) / size, 1)
        at += size
        if high - low > 0.01:
            low, high = (1 - high, 1 - low) if turned else (low, high)
            out.append(ref if (low, high) == (0, 1) else f"{ref}[{low:.5f}:{high:.5f}]")
    return out


def _edges(piece):
    shape = dict(piece["shape"])
    kind = shape.pop("kind", "edges")
    return {n: c.tolist() for n, c in SHAPES[kind](**shape)}


def _swap(value, side):
    """The right-hand piece's placing: every "*" becomes its side."""
    if isinstance(value, dict):
        return {k: -v if side == "R" and k == "x" else _swap(v, side) for k, v in value.items()}
    if isinstance(value, list):
        return [_swap(v, side) for v in value]
    return value.replace("*", side) if isinstance(value, str) and side else value


def share(run, a, b, mirrored=False, at=None):
    """The part of a run of vertices from a to b, 0 to 1 along it; at least one edge. A right piece is counted
    from the other end, like its left one, so that both get the same number of cells. "at": see places."""
    if at:
        first, last = (int(np.abs(np.array(at) - v).argmin()) for v in (a, b))
        first = min(first, len(run) - 2)
        return [int(k) for k in run][first : max(last, first + 1) + 1]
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

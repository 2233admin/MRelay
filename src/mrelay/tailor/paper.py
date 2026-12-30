# SPDX-License-Identifier: GPL-3.0-only
"""The pattern as a cutter needs it, at full size: seam allowance, notches, grain line, labels, cloth needed.

Written as SVG and PDF (one sheet, or tiled on A4 with a frame to glue along) and as DXF with the layers of
the
AAMA/ASTM D6673 pattern exchange, which pattern CAD and Marvelous Designer read: 1 cut line, 14 sewing line,
4 notches, 7 grain line, 8 inner lines, 13 drill holes. No bpy here.
"""

from __future__ import annotations

import math

import numpy as np

from .curve import length

ALLOWANCE = 0.010
HEM = 0.030
NOTCH = 0.005
TURNED = {"hem", "cuff"}  # edges that are folded back, where nothing is sewn to them
PAPER = {"A4": (0.210, 0.297), "A3": (0.297, 0.420), "Letter": (0.2159, 0.2794)}


def _offset(curve, by):
    """The line `by` outside a stretch of a counter-clockwise outline."""
    way = np.gradient(curve, axis=0)
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-12)[:, None]
    return curve + by * np.c_[way[:, 1], -way[:, 0]]


def _meet(a, b, most):
    """Two offset lines brought to one corner: cut where they cross, else run on until they meet."""
    for i in range(len(a) - 1, max(len(a) // 2 - 1, 0), -1):
        p, r = a[i - 1], a[i] - a[i - 1]
        q, s = b[:-1], np.diff(b, axis=0)
        cross = r[0] * s[:, 1] - r[1] * s[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = ((q[:, 0] - p[0]) * s[:, 1] - (q[:, 1] - p[1]) * s[:, 0]) / cross
            u = ((q[:, 0] - p[0]) * r[1] - (q[:, 1] - p[1]) * r[0]) / cross
        hit = np.flatnonzero((t >= 0) & (t <= 1) & (u >= 0) & (u <= 1))
        if len(hit) and hit[0] < len(b) / 2:
            at = p + t[hit[0]] * r
            return np.vstack([a[:i], at]), np.vstack([at, b[hit[0] + 1 :]])
    p, r = a[-1], a[-1] - a[-2]
    q, s = b[0], b[1] - b[0]
    cross = r[0] * s[1] - r[1] * s[0]
    if abs(cross) > 1e-3 * np.linalg.norm(r) * np.linalg.norm(s):
        t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / cross
        at = p + t * r
        if t > 0 and np.linalg.norm(at - p) < most and np.linalg.norm(at - q) < most:
            return np.vstack([a, at]), np.vstack([at, b])
    return a, b


class Sheet:
    """One piece ready to cut."""

    def __init__(self, plan, name, allowance, hem):
        self.name, self.plan = name, plan
        info = plan.info[name]
        self.cloth = info["cloth"]
        self.times = 2 if name[:-1] + "R" in plan.flipped and name.endswith("L") else 1
        self.title = name[:-1].strip() if self.times == 2 else name
        edges = plan.outline[name]
        sewn = {ref[1] for seam in plan.seams for ref in seam if ref[0] == name}
        given = info.get("allowance", {})
        rim, self.inner, self.drills = [], [], []
        k = 0
        while k < len(edges):  # a dart is not cut out: the cut line runs straight over it
            edge, curve = edges[k]
            if " <" in edge and k + 1 < len(edges):
                after = edges[k + 1][1]
                self.inner += [curve, after]
                if np.linalg.norm(curve[-1] - (curve[0] + after[-1]) / 2) > 0.01:
                    self.drills.append(curve[-1] + 0.012 * _unit((curve[0] + after[-1]) / 2 - curve[-1]))
                rim.append((edge, np.vstack([curve[0], after[-1]]), True))
                k += 2
                continue
            rim.append((edge, curve, edge in sewn))
            k += 1
        self.sew = np.vstack([c[:-1] for _, c, _ in rim])
        wide = [_wide(given, e, hem if not s and _bare(e) in TURNED else allowance) for e, _, s in rim]
        lines = [_offset(c, w) for (_, c, _), w in zip(rim, wide, strict=True)]
        for i in range(len(lines)):
            j = (i + 1) % len(lines)
            lines[i], lines[j] = _meet(lines[i], lines[j], 2.5 * max(wide[i], wide[j], 0.004))
        self.cut = np.vstack(lines)
        self.inner += [c for _, c in plan.lines[name]]
        self.notches, self.numbers = [], []
        self._mark(plan, given, allowance)
        low, high = self.sew.min(0), self.sew.max(0)
        tall = 0.6 * (high[1] - low[1])
        middle = self._inside((low + high) / 2)
        self.grain = np.array([np.subtract(middle, (0, tall / 2)), np.add(middle, (0, tall / 2))])
        if high[0] - low[0] > 4 * (high[1] - low[1]):  # a long band is easier to read along its length
            self.grain = np.array([np.subtract(middle, (0, tall / 2)), np.add(middle, (0, tall / 2))])
        self.middle = middle

    def _inside(self, at):
        """The middle of the widest stretch at that height."""
        a, b = self.sew, np.roll(self.sew, -1, axis=0)
        cross = (a[:, 1] - at[1]) * (b[:, 1] - at[1]) < 0
        t = (at[1] - a[cross, 1]) / (b[cross, 1] - a[cross, 1])
        x = np.sort(a[cross, 0] + t * (b[cross, 0] - a[cross, 0]))
        if len(x) < 2:
            return at
        k = int(np.argmax(np.diff(x)[::2]))
        return np.array((x[2 * k : 2 * k + 2].mean(), at[1]))

    def _mark(self, plan, given, allowance):
        """Notches: where a seam begins and ends inside an edge, and at its middle; two where back meets
        back."""
        for number, seam in enumerate(plan.seams, 1):
            for piece, edge, a, b in seam:
                if piece != self.name or " <" in edge or " >" in edge:
                    continue
                curve = plan.edge(piece, edge)
                if not any(edge == e for e, _ in plan.outline[piece]):
                    continue
                shares = [(a + b) / 2, *(s for s in (a, b) if 0.01 < s < 0.99)]
                for s in shares:
                    p, out = _at(curve, s)
                    twice = all("back" in f"{r[0]} {r[1]}".lower() for r in seam)
                    for shift in (-0.0025, 0.0025) if twice and s == shares[0] else (0.0,):
                        q = p + shift * np.array((-out[1], out[0]))
                        deep = _wide(given, edge, allowance)
                        self.notches.append(np.array([q + deep * out, q + (deep - NOTCH) * out]))
                p, out = _at(curve, a + 0.38 * (b - a))
                self.numbers.append((p - 0.008 * out, str(number)))

    def moved(self, by):
        new = object.__new__(Sheet)
        new.__dict__.update(self.__dict__)
        for key in ("cut", "sew", "grain", "middle"):
            setattr(new, key, getattr(self, key) + by)
        for key in ("inner", "drills", "notches"):
            setattr(new, key, [v + by for v in getattr(self, key)])
        new.numbers = [(p + by, t) for p, t in self.numbers]
        return new


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-12)


def _bare(edge):
    return edge.rstrip("0123456789").strip()


def _wide(given, edge, usual):
    """The allowance written for an edge, also under the name it had before a dart split it."""
    return float(given.get(edge, given.get(_bare(edge), usual)))


def _at(curve, share):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    s = share * d[-1]
    p, a, b = (
        np.array([np.interp(v, d, curve[:, k]) for k in (0, 1)])
        for v in (s, max(s - 1e-3, 0), min(s + 1e-3, d[-1]))
    )
    way = _unit(b - a)
    return p, np.array((way[1], -way[0]))


def sheets(plan, allowance=ALLOWANCE, hem=HEM):
    return [Sheet(plan, name, allowance, hem) for name in plan.outline if name not in plan.flipped]


def laid(pieces, wide, gap=0.01, times=False):
    """The pieces side by side on a roll `wide` across, tallest first: [(piece, moved)], and the length
    used."""
    todo = [p for p in pieces for _ in range(p.times if times else 1)]
    todo.sort(key=lambda p: -np.ptp(p.cut[:, 1]))
    rows, out = [], []  # a row: [y, height, x used]
    for p in todo:
        w, h = np.ptp(p.cut, axis=0) + gap
        row = next((r for r in rows if h <= r[1] + 1e-9 and r[2] + w <= wide), None)
        if row is None:
            y = rows[-1][0] + rows[-1][1] if rows else 0.0
            row = [y, h, 0.0]
            rows.append(row)
        out.append(p.moved(np.array((row[2], row[0])) - p.cut.min(0) + gap / 2))
        row[2] += w
    return out, (rows[-1][0] + rows[-1][1] if rows else 0.0)


def cloth_needed(pieces, wide=1.45):
    """Metres of each cloth from a roll `wide` across, laid by the rectangle: a little more than a good
    marker."""
    out = {}
    for cloth in dict.fromkeys(p.cloth for p in pieces):
        mine = [p for p in pieces if p.cloth == cloth]
        across = max(np.ptp(p.cut[:, 0]) for p in mine) + 0.01
        out[cloth] = round(laid(mine, max(wide, across), times=True)[1], 2)
        if across > wide:
            out[cloth] = f"{out[cloth]}（有一块长 {across:.2f} 米，要拼接或直裁）"
    return out


# ---- writing
# ------------------------------------------------------------------------------------------------


def _label(p):
    return f"{p.title}  x{p.times}  {p.cloth}"


def svg(placed, size):
    """At true size: 1 unit is 1 mm."""
    w, h = (1000 * v for v in size)

    def path(points, close=False):
        text = " ".join(f"{1000 * x:.2f},{h - 1000 * y:.2f}" for x, y in points)
        return f'<{"polygon" if close else "polyline"} points="{text}"'

    out = []
    for p in placed:
        out.append(path(p.cut, True) + ' fill="none" stroke="#000" stroke-width=".5"/>')
        out.append(
            path(p.sew, True) + ' fill="none" stroke="#06c" stroke-width=".3" stroke-dasharray="3 1.5"/>'
        )
        out += [path(c) + ' fill="none" stroke="#06c" stroke-width=".3"/>' for c in p.inner]
        out += [path(c) + ' fill="none" stroke="#c00" stroke-width=".6"/>' for c in p.notches]
        out += [
            f'<circle cx="{1000 * x:.2f}" cy="{h - 1000 * y:.2f}" r="1" fill="none" stroke="#c00" '
            f'stroke-width=".3"/>'
            for x, y in p.drills
        ]
        out.append(path(_arrow(p.grain)) + ' fill="none" stroke="#000" stroke-width=".4"/>')
        texts = [(np.add(p.middle, (0.004, 0)), _label(p), 6), *((at, t, 4) for at, t in p.numbers)]
        for at, text, tall in texts:
            safe = text.replace("&", "&amp;").replace("<", "&lt;")
            out.append(
                f'<text x="{1000 * at[0]:.1f}" y="{h - 1000 * at[1]:.1f}" font-family="sans-serif" '
                f'font-size="{tall}">{safe}</text>'
            )
    out.append(path(_square(size)) + ' fill="none" stroke="#000" stroke-width=".3"/>')
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.1f}mm" height="{h:.1f}mm" viewBox="0 0 '
        f'{w:.1f} {h:.1f}">'
        '<rect width="100%" height="100%" fill="white"/>' + "\n".join(out) + "</svg>"
    )


def _arrow(line):
    a, b = line
    s = min(0.006, 0.2 * (b - a)[1])
    return np.array(
        [
            np.add(a, (s / 2, s)),
            a,
            np.add(a, (-s / 2, s)),
            a,
            b,
            np.add(b, (s / 2, -s)),
            b,
            np.add(b, (-s / 2, -s)),
        ]
    )


def _square(size, side=0.05):
    """A square of 5 cm in the upper right corner, to check that the printer kept the size."""
    x, y = size[0] - side - 0.004, size[1] - side - 0.004
    return np.array([(x, y), (x + side, y), (x + side, y + side), (x, y + side), (x, y)])


def pdf(placed, size, paper=None):
    """Bytes of a PDF: one page as large as the pattern, or pages of `paper` with 1 cm to overlap."""
    lines, texts = [], []
    for p in placed:
        lines += [(np.vstack([p.cut, p.cut[:1]]), "0 G 1.2 w [] 0 d"), (_arrow(p.grain), "0 G .8 w [] 0 d")]
        lines.append((np.vstack([p.sew, p.sew[:1]]), "0 .3 .8 RG .7 w [6 3] 0 d"))
        lines += [(c, "0 .3 .8 RG .7 w [] 0 d") for c in p.inner]
        lines += [(c, ".8 0 0 RG 1.4 w [] 0 d") for c in p.notches]
        for q in p.drills:
            t = np.linspace(0, 2 * math.pi, 13)
            lines.append((q + 0.001 * np.c_[np.cos(t), np.sin(t)], ".8 0 0 RG .7 w [] 0 d"))
        texts += [(np.add(p.middle, (0.004, 0)), _label(p), 14), *((at, t, 9) for at, t in p.numbers)]
    lines.append((_square(size), "0 G .8 w [] 0 d"))
    unit = 72 / 0.0254
    if paper is None:
        pages = [((0.0, 0.0), size, "")]
        sheet = size
    else:
        sheet = PAPER[paper]
        edge, over = 0.008, 0.010
        step = (sheet[0] - 2 * edge - over, sheet[1] - 2 * edge - over)
        across, down = (max(1, math.ceil((size[k] - over) / step[k] - 1e-6)) for k in (0, 1))
        pages = []
        for j in range(down):
            for i in range(across):
                corner = (i * step[0] - edge, size[1] - (j + 1) * step[1] - over - edge)
                pages.append((corner, sheet, f"{'ABCDEFGHIJKLMNOPQRSTUVWXYZ'[j % 26]}{i + 1}"))
        frame = np.array([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])
    parts = []
    for corner, (w, h), tag in pages:
        out = []
        drawn = 0
        if tag:
            box = (edge * unit, edge * unit, (w - 2 * edge) * unit, (h - 2 * edge) * unit)
            out.append("q {:.2f} {:.2f} {:.2f} {:.2f} re W n".format(*box))
        for curve, pen in lines:
            q = (np.asarray(curve) - corner) * unit
            if q[:, 0].max() < 0 or q[:, 1].max() < 0 or q[:, 0].min() > w * unit or q[:, 1].min() > h * unit:
                continue
            drawn += 1
            run = " ".join(f"{x:.2f} {y:.2f} {'l' if k else 'm'}" for k, (x, y) in enumerate(q))
            out.append(f"{pen} {run} S")
        for at, text, tall in texts:
            x, y = (np.asarray(at) - corner) * unit
            if -200 < x < w * unit and 0 < y < h * unit:
                code = text.encode("utf-16-be").hex()
                out.append(f"BT /F1 {tall} Tf {x:.1f} {y:.1f} Td <{code}> Tj ET")
        if tag:
            if not drawn:
                continue  # nothing on this page
            q = (frame * (w - 2 * edge, h - 2 * edge) + edge) * unit
            run = " ".join(f"{x:.2f} {y:.2f} {'l' if k else 'm'}" for k, (x, y) in enumerate(q))
            out.append(f"Q .6 G .5 w [2 2] 0 d {run} S")
            code = tag.encode("utf-16-be").hex()
            out.append(
                f"BT .4 g /F1 16 Tf {(edge + 0.004) * unit:.1f} {(edge + 0.004) * unit:.1f} Td "
                f"<{code}> Tj ET 0 g"
            )
        parts.append(((w * unit, h * unit), "\n".join(out).encode("ascii")))
    return _pdf(parts), len(parts)


def _pdf(pages):
    """A small PDF writer. The font is one every reader brings along for Chinese; nothing is embedded."""
    font = (
        "<< /Type /Font /Subtype /Type0 /BaseFont /STSong-Light /Encoding /UniGB-UCS2-H "
        "/DescendantFonts [<< /Type "
        "/Font /Subtype /CIDFontType0 /BaseFont /STSong-Light /CIDSystemInfo << /Registry (Adobe) "
        "/Ordering (GB1) "
        "/Supplement 2 >> /DW 1000 /W [1 95 500] /FontDescriptor << /Type /FontDescriptor /FontName "
        "/STSong-Light "
        "/Flags 6 /FontBBox [-25 -254 1000 880] /ItalicAngle 0 /Ascent 880 /Descent -120 /CapHeight "
        "880 /StemV 93 "
        ">> >>] >>"
    )
    kids = " ".join(f"{4 + 2 * k} 0 R" for k in range(len(pages)))
    things = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode(),
        font.encode(),
    ]
    for k, ((w, h), body) in enumerate(pages):
        things.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.2f} {h:.2f}] /Contents {5 + 2 * k} 0 R "
            "/Resources << /Font << /F1 3 0 R >> >> >>".encode()
        )
        things.append(f"<< /Length {len(body)} >>\nstream\n".encode() + body + b"\nendstream")
    out, places = bytearray(b"%PDF-1.4\n"), []
    for k, thing in enumerate(things, 1):
        places.append(len(out))
        out += f"{k} 0 obj\n".encode() + thing + b"\nendobj\n"
    start = len(out)
    out += f"xref\n0 {len(things) + 1}\n0000000000 65535 f \n".encode()
    out += b"".join(f"{p:010d} 00000 n \n".encode() for p in places)
    out += f"trailer << /Size {len(things) + 1} /Root 1 0 R >>\nstartxref\n{start}\n%%EOF\n".encode()
    return bytes(out)


def dxf(pieces, style):
    """AAMA/ASTM pattern exchange: a block for every piece, millimetres."""
    out = [
        "0",
        "SECTION",
        "2",
        "HEADER",
        "9",
        "$INSUNITS",
        "70",
        "4",
        "0",
        "ENDSEC",
        "0",
        "SECTION",
        "2",
        "BLOCKS",
    ]

    def poly(points, layer, close):
        out.extend(["0", "POLYLINE", "8", str(layer), "66", "1", "70", "1" if close else "0"])
        for x, y in points:
            out.extend(["0", "VERTEX", "8", str(layer), "10", f"{1000 * x:.3f}", "20", f"{1000 * y:.3f}"])
        out.extend(["0", "SEQEND", "8", str(layer)])

    def text(at, value, layer=1):
        x, y = 1000 * np.asarray(at)
        out.extend(["0", "TEXT", "8", str(layer), "10", f"{x:.3f}", "20", f"{y:.3f}", "40", "5", "1", value])

    def plain(value):
        return "".join(c if ord(c) < 128 else f"\\U+{ord(c):04X}" for c in value)

    for p in pieces:
        name = plain(p.title).replace(" ", "_")
        out.extend(["0", "BLOCK", "8", "1", "2", name, "70", "0", "10", "0", "20", "0"])
        poly(p.cut, 1, True)
        poly(p.sew, 14, True)
        for curve in p.inner:
            poly(curve, 8, False)
        a, b = 1000 * p.grain
        out.extend(
            [
                "0",
                "LINE",
                "8",
                "7",
                "10",
                f"{a[0]:.3f}",
                "20",
                f"{a[1]:.3f}",
                "11",
                f"{b[0]:.3f}",
                "21",
                f"{b[1]:.3f}",
            ]
        )
        for tip in p.notches:
            x, y = 1000 * tip[0]
            out.extend(
                ["0", "POINT", "8", "4", "10", f"{x:.3f}", "20", f"{y:.3f}", "39", f"{1000 * NOTCH:.1f}"]
            )
        for x, y in p.drills:
            out.extend(["0", "POINT", "8", "13", "10", f"{1000 * x:.3f}", "20", f"{1000 * y:.3f}"])
        said = [
            f"Piece Name: {plain(p.title)}",
            "Size: M",
            f"Quantity: {p.times}",
            f"Material: {plain(p.cloth)}",
        ]
        for k, value in enumerate(said):
            text(p.middle - (0, 0.008 * k), value)
        out.extend(["0", "ENDBLK", "8", "1"])
    out.extend(["0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"])
    for p in pieces:
        name = plain(p.title).replace(" ", "_")
        out.extend(["0", "INSERT", "8", "1", "2", name, "10", "0", "20", "0"])
    text((0, 0), f"Style Name: {plain(style)}")
    text((0, -0.01), "Units: METRIC")
    out.extend(["0", "ENDSEC", "0", "EOF"])
    return "\n".join(out) + "\n"


# ---- what a pattern maker checks before cutting
# ---------------------------------------------------------------


def faults(plan):
    """Seams that do not fit, corners that will show a point or a dent, darts with unequal legs."""
    said = []
    for (one, two), (x, y) in zip(plan.seams, plan.seam_lengths(), strict=True):
        if one[0] in plan.flipped or two[0] in plan.flipped:
            continue
        names = f"{one[0]}.{one[1]} 和 {two[0]}.{two[1]}"
        long, short = max(x, y), min(x, y)
        if " <" in one[1] or " >" in one[1]:
            if long - short > 0.003:
                said.append(f"省 {names}：两条腿差 {1000 * (long - short):.0f} 毫米，要一样长")
            continue
        ease = long / short - 1
        limit = 0.08 if "cap" in one[1] + two[1] else 0.02
        if long - short > 0.002 and limit < ease < 0.2:
            said.append(
                f"{names}：差 {1000 * (long - short):.0f} 毫米（{100 * ease:.0f}%），"
                "平缝嫌长、抽褶嫌少；要么修齐，要么抽到 20% 以上"
            )
    said += _corners(plan)
    return said


def _corners(plan):
    """At the end of a seam the two outlines together must run on straight: there it is a neck, a hem, a
    waist."""
    said = []

    def corner(name, edge, end):
        edges = plan.outline[name]
        k = next((i for i, (e, _) in enumerate(edges) if e == edge), None)
        if k is None:
            return None
        here, side = edges[k][1], edges[(k + (1 if end else -1)) % len(edges)]
        a = _unit(_near(here, end) - here[-1 if end else 0])
        b = _unit(_near(side[1], not end) - side[1][0 if end else -1])
        return math.degrees(math.acos(float(np.clip(a @ b, -1, 1)))), side[0]

    for one, two in plan.seams:
        if one[2:] != (0.0, 1.0) or two[2:] != (0.0, 1.0) or one[0] in plan.flipped or two[0] in plan.flipped:
            continue
        a, b = plan.edge(*one[:2]), plan.edge(*two[:2])
        if any(" <" in e or " >" in e for e in (one[1], two[1])) or not 0.9 < length(a) / length(b) < 1.1:
            continue
        turned = (a[-1] - a[0]) @ (b[-1] - b[0]) < 0
        for end in (False, True):
            p, q = corner(*one[:2], end), corner(*two[:2], end != turned)
            if p is None or q is None or " <" in p[1] + q[1] or " >" in p[1] + q[1]:
                continue
            both = p[0] + q[0]
            if 20 < abs(both - 180) < 70:
                word = "凸出一个尖" if both < 180 else "凹进一个角"
                said.append(
                    f"{one[0]}.{one[1]} 缝上 {two[0]}.{two[1]} 后，在 {p[1]} / {q[1]} 那头合起来 {both:.0f} "
                    f"度，"
                    f"会{word}；把两边的角修到加起来 180 度"
                )
    return said


def _near(curve, end, far=0.012):
    line = curve[::-1] if end else curve
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    return np.array([np.interp(min(far, d[-1]), d, line[:, k]) for k in (0, 1)])

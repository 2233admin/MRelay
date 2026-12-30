# SPDX-License-Identifier: GPL-3.0-only
"""The pattern maker's steps: measurements become blocks, blocks become a design.

"size" and "draft" of a pattern (see pattern.py) are written out as ordinary pieces and seams here. A step
is an object with "do"; lengths are metres, everything after "do" and "piece" may be left out where a
value is shown:

bodice   "ease": 0.12, "waist ease": 0.06 (all round), "darts": {"front": 0.14, ...} (how the waist is
         taken in), "fit": {"chest": 0, "back": 0, "shoulder": 0, "neck": 0, "long": 0.005} (wider across,
         longer to the waist, after a fitting), "name": "Front *", "back": "Back *". The Bunka block.
         Edges: waist, side, armhole, shoulder, neck, center; darts: front: "bust" (in the armhole), "front",
         "side front"; back: "blade" (in the shoulder), "back", "side back". Fitted: ease 0.09 and waist
         ease 0.05; a shirt 0.12 and more. A real corset is drawn smaller than the body, which gives way; here
         the body is hard and the seams would stay open.
skirt    "long": 0.5, "ease": 0.04, "waist ease": 0.01, "flare": 0, "name": "Skirt front *", "back":
         "Skirt back *"; with "front waist": "Front *.waist", "back waist": "Back *.waist" its waist gets
         their lengths. Edges: hem, side, waist, center; darts "front 1", "front 2", "back 1", "back 2".
         With "pleats": 20 (all round) and "deep": 0.038 it is a knife-pleated skirt, one straight cloth in
         front ("Skirt front") and one behind, folded and pressed; edges hem, waist, side L, side R.
sleeve   "name": "Sleeve *", "front": ["Front *.armhole"], "back": ["Back *.armhole"], "ease": 0.04,
         "cuff" (round the wrist), "long", "cap" (how high; lower is wider and easier to move in). It is
         drafted from the armholes and sewn into them. Edges: cuff, under back, cap back, cap front, under
         front.
band     "name", "on": [edges it is sewn to, in order], "high": 0.04, "rise": 0 (0.01 to 0.015 for a
         collar stand), "extra": 0 (to overlap). Edges: bottom, end 1, top, end 2. On "Sleeve *.cuff" it is
         a cuff: it goes on where the sleeve ends, and is closed; draft the sleeve so much shorter ("long").
collar   "name": "Collar", "stand": 0.03 (high), "fall": 0.045 (how deep the leaf is at the back; 0 for
         a stand alone), "point": 0.03 (how far its tips reach past the leaf), "on": the necklines from the
         wearer's right front to the left. Drafted from the length of the neckline. Pieces "Collar stand"
         (bottom, end 1, top, end 2) and "Collar" (outer, end 1, inner, end 2). Collars and
         bands are fused, lined with something firm; "fused": false leaves them soft.
turn     "piece", "dart", "to": edge, "at": 0.5: the dart is shut and opens there instead. "part": 0.5
         with "name" leaves half of it; "fill": true gives cloth instead of a dart: a skirt dart turned
         into the hem.
cut      "piece", "from", "to", "through": [[x, y], ...], "into": [left, right], "edge": "cut": two
         pieces, seen along the line, and their seam. from and to are a dart ("bust") or a place on an
         edge ("waist@0.4"). From dart to dart it is a princess line and both darts vanish in it. null in
         `into` throws that part away: so a neckline is lowered or a top made strapless.
spread   "piece", "from": edge, "to": edge, "top": 0, "bottom": 0.2: slashed between them and opened by so
         much in all. The same above and below for gathers, only one of them for flare, a puffed cap or a
         bell sleeve.
pleats   "piece", "edge", "to": edge, "count", "deep": 0.04: tucks sewn shut along the edge.
unfold   "piece": "Front *", "into": "Front": cut on the fold, both halves in one. For a back give the
         bodice "darts": {"center back": 0}, so that its centre is straight.

A name ending in * is a left and a right piece; draw the wearer's left. An edge keeps its name through all
of it: "Front *.armhole" is the armhole of the front on whichever pieces it has come to lie, without the
darts in it, and seams, bands and sleeves may go on naming it so. Blocks and cuts sew themselves; what
joins two blocks, as a skirt and a bodice, goes into "seams". An entry in "pieces" with the name of a
drafted piece adds cloth, place, hold or lines to it. No bpy here.
"""

from __future__ import annotations

import math
import re
from itertools import pairwise

import numpy as np

from . import blocks
from .curve import length

SMOOTH = 0.03  # metres of a style line over which its corners are rounded


class Part:
    """A stretch of outline: its edge, its curve, and where it came from, to find it again."""

    def __init__(self, edge, curve, home=None, at=0.0, span=1.0, also=()):
        self.edge, self.curve, self.home = edge, np.asarray(curve, float), home
        # its place among the parts of the first outline, and the room it has there
        self.at, self.span = at, span
        self.also = also  # what it was called as (piece, edge) before its piece was cut on the fold

    def like(self, curve):
        return Part(self.edge, curve, self.home, self.at, self.span, self.also)

    def share(self, curve, k, n):
        """The k-th of n parts this one is cut into."""
        return Part(self.edge, curve, self.home, self.at + self.span * k / n, self.span / n, self.also)

    def was(self, piece, edge):
        return any(name in _kin(piece) and e == edge for name, e in (self.home or ("", ""), *self.also))

    @property
    def dart(self):
        return self.edge[:-2] if self.edge.endswith((" <", " >")) else None


class Draft:
    def __init__(self, size):
        self.size, self.pieces, self.info, self.seams, self.marks = size, {}, {}, [], {}
        self.kept = {}  # by first edge: which stretch of it is left, where a part was thrown away
        self.cut_away = set()  # first edges of which nothing is left
        self.pressed = []  # seams with a fold
        self.facing = set()  # seams whose two edges run towards each other; those of two blocks run alike

    # ---- pieces
    # ----------------------------------------------------------------------------------------------

    def put(self, name, edges, step, place):
        if name in self.pieces:
            raise ValueError(f"板片 {name} 已经有了")
        self.pieces[name] = [Part(e, c, (name, e), float(k)) for k, (e, c) in enumerate(edges)]
        self.info[name] = {
            "place": step.get("place") or place,
            **{k: step[k] for k in ("cloth", "fused") if k in step},
        }

    def get(self, name):
        if name not in self.pieces:
            raise ValueError(f"draft 里还没有板片 {name}；现有 {sorted(self.pieces)}")
        return self.pieces[name]

    def lines(self, ref):
        """The parts an edge "Piece.edge" now consists of, in the order of the first outline."""
        piece, _, edge = ref.rpartition(".")
        found = [
            (p.at, name, p) for name, parts in self.pieces.items() for p in parts
            if p.was(piece, edge) or (name in _kin(piece) and p.edge == edge)
        ]  # fmt: skip
        if not found:
            raise ValueError(f"找不到边 {ref}")
        return [(name, p) for _, name, p in sorted(found, key=lambda f: f[0])]

    def long(self, refs):
        refs = [refs] if isinstance(refs, str) else refs
        return sum(length(p.curve) for ref in refs for _, p in self.lines(ref))

    def upright(self, z=0.0, side="front"):
        return {"kind": "panel", "side": side, "y": -0.22 if side == "front" else 0.22, "z": z}

    # ---- steps
    # -----------------------------------------------------------------------------------------------

    def bodice(self, s):
        made = blocks.bodice(
            self.size,
            s.get("ease", 0.12),
            s.get("waist ease", 0.06),
            s.get("darts"),
            {"long": 0.005, **(s.get("fit") or {})},
        )
        front, back = s.get("name", "Front *"), s.get("back", "Back *")
        z = float(self.size.get("waist height", 1.05))
        self.put(front, made["front"], s, self.upright(z))
        self.put(back, made["back"], s, self.upright(z, "back"))
        self.seams += [[f"{front}.{e}", f"{back}.{e}"] for e in ("side", "shoulder")]
        self.seams += [[_side(f"{n}.center", "L"), _side(f"{n}.center", "R")] for n in (front, back)]

    def pleated(self, s):
        """A skirt in knife pleats: one straight cloth. At the hip every pleat shows hip / count and `deep`
        lies under it twice; towards the waist more goes under, and there it is sewn shut."""
        count, deep, long = int(s["pleats"]), float(s.get("deep", 0.038)), float(s.get("long", 0.4))
        if count < 4 or count % 2:
            raise ValueError("skirt 的 pleats 是整圈的褶数，要是双数，至少 4")
        each = count // 2
        hip = (float(self.size["hip"]) + float(s.get("ease", 0.06))) / count
        period, down = hip + 2 * deep, float(self.size.get("hip depth", 0.2))
        z = float(self.size.get("waist height", 1.05))
        names = s.get("name", "Skirt front"), s.get("back", "Skirt back")
        for name, side, on in zip(names, ("front", "back"), ("Front *.waist", "Back *.waist"), strict=True):
            on = s.get(f"{side} waist", on)
            on = [on.replace("*", k, 1) for k in "LR"] if isinstance(on, str) else on
            wide = self.long(on)
            waist = wide / each
            if not waist < period:
                raise ValueError(f"{name}：腰上每褶露出 {waist:.3f}，比一褶的布 {period:.3f} 还宽；加深 deep")
            place = {"kind": "pleats", "side": side, "count": each, "period": period, "at": z}
            place |= {"waist": waist, "hip": hip, "deep": down}
            box = [("hem", [[0, -long], [wide, -long]]), ("side L", [[wide, -long], [wide, 0]])]
            box += [("waist", [[wide, 0], [0, 0]]), ("side R", [[0, 0], [0, -long]])]
            self.put(name, [(e, np.array(c, float)) for e, c in box], s, place)
            at = 0.0
            for ref in on:
                to = at + self.long(ref) / wide
                self.seams.append([f"{name}.waist[{at:.6f}:{min(to, 1):.6f}]", ref])
                at = to
            self.pleats({"piece": name, "edge": "waist", "to": "hem", "count": each, "deep": period - waist})
            x = np.vstack([p.curve for p in self.pieces[name]])[:, 0]
            lines, press = {}, {}
            for k in range(each):
                inner = (k + 0.5) * period
                outer = [(k * period + shown / 2, -y) for shown, y in ((waist, 0.0), (hip, down))]
                for fold, angle, way in (
                    ("over", -170, [*outer, (outer[1][0], -long)]),
                    ("under", 170, [(inner, 0.0), (inner, -long)]),
                ):
                    way = [[x.min() + a if side == "front" else x.max() - a, b] for a, b in way]
                    way = [list(run) for run in pairwise(way)]
                    lines[f"{fold} {k + 1}"], press[f"{fold} {k + 1}"] = way, angle
            # large faces would cut through the layer below where the hip turns
            self.info[name] |= {"lines": lines, "press": press, "mesh": float(s.get("mesh", deep / 4.5))}
            # the hem has a point at every fold, or a face there would lie across it
            parts = self.pieces[name]
            k = _only(parts, "hem")
            (a, y), b = parts[k].curve[0], parts[k].curve[-1][0]
            feet = [a, *sorted(way[-1][-1][0] for way in lines.values()), b]
            feet = [np.array([[p, y], [q, y]]) for p, q in pairwise(feet)]
            parts[k : k + 1] = [parts[k].share(c, i, len(feet)) for i, c in enumerate(feet)]
        self.seams += [[f"{names[0]}.side {k}", f"{names[1]}.side {k}"] for k in "LR"]

    def skirt(self, s):
        if "pleats" in s:
            return self.pleated(s)
        made = blocks.skirt(
            self.size,
            s.get("long", 0.5),
            s.get("ease", 0.04),
            s.get("waist ease", 0.01),
            s.get("flare", 0.0),
            [self.long(s[k]) for k in ("front waist", "back waist")] if "front waist" in s else None,
        )
        front, back = s.get("name", "Skirt front *"), s.get("back", "Skirt back *")
        z = float(self.size.get("waist height", 1.05))
        self.put(front, made["front"], s, self.upright(z))
        self.put(back, made["back"], s, self.upright(z, "back"))
        self.seams.append([f"{front}.side", f"{back}.side"])
        self.seams += [[_side(f"{n}.center", "L"), _side(f"{n}.center", "R")] for n in (front, back)]

    def sleeve(self, s):
        name = s.get("name", "Sleeve *")
        front, back = s.get("front", ["Front *.armhole"]), s.get("back", ["Back *.armhole"])
        made = blocks.sleeve(
            self.size,
            self.long(front),
            self.long(back),
            s.get("ease", 0.04),
            s.get("cuff"),
            s.get("long"),
            s.get("cap"),
        )
        high = max(c[:, 1].max() for _, c in made)
        self.put(
            name,
            made,
            s,
            {"kind": "tube", "axis": "arm *", "at": round(high + 0.03, 4), "wrap": 340, "cap": True},
        )
        self.seams += [[f"{name}.cap front", _one(front)], [f"{name}.cap back", _one(back)]]
        self.seams.append([f"{name}.under front", f"{name}.under back"])

    def band(self, s):
        s = {"fused": True, **s}
        long, high = self.long(s["on"]) + s.get("extra", 0.0), s.get("high", 0.04)
        place, by, first = self.upright(1.0), "bottom", s["on"][0].rpartition(".")
        end = self.info[first[0]]["place"] if first[0] in self.info else {}
        if first[2].split("[")[0] == "cuff" and "at" in end:  # it goes on where the sleeve ends
            by, place = "top", {**end, "at": float(end["at"]) + high + 0.004, "wrap": 330}
            place.pop("cap", None)
        self.put(s["name"], blocks.band(long, high, s.get("rise", 0.0)), s, place)
        at, whole = s.get("extra", 0.0) / 2, long
        for ref in s["on"]:
            to = at + self.long(ref)
            a, b = at / whole, min(to / whole, 1)
            a, b = (1 - b, 1 - a) if by == "top" else (a, b)
            self.seams.append([f"{s['name']}.{by}[{max(a, 0):.6f}:{b:.6f}]", ref])
            at = to
        if by == "top" and not s.get("extra"):
            self.seams.append([f"{s['name']}.end 1", f"{s['name']}.end 2"])

    def collar(self, s):
        """A stand round the neck and, unless "fall" is 0, the leaf that is turned down over it."""
        s = {"fused": True, **s}
        name, on = s.get("name", "Collar"), s.get("on", NECK)
        long = self.long(on)
        stand, leaf = blocks.collar(long, s.get("stand", 0.03), s.get("fall", 0.045), s.get("point", 0.03))
        foot = name + " stand"
        # hung open in front, as it is put on: so it is wide enough for neck and shoulders without a stretch
        ring = {"kind": "cone", "axis": "neck", "side": "back", "wrap": 300, "above": list(on)}
        ring["by"] = s.get("stand", 0.03) + 0.015
        self.put(foot, stand, s, ring)
        at = 0.0
        for ref in on:
            end = at + self.long(ref) / long
            self.seams.append([f"{foot}.bottom[{at:.6f}:{min(end, 1):.6f}]", ref])
            at = end
        if leaf:
            self.put(name, leaf, s, {**ring, "wrap": 262, "over": foot})
            self.pressed.append([f"{name}.inner", f"{foot}.top", {"fold": 170}])

    def turn(self, s):
        """The outline between the dart and the new place turns about the tip until the dart is shut. With
        "fill"
        the opening is not a new dart but cloth: that much more flare."""
        parts, dart, share = self.get(s["piece"]), s["dart"], float(s.get("part", 1))
        if not 0 < share <= 1:
            raise ValueError("part 要在 0 到 1 之间")
        name = s.get("name", dart)
        k = _dart(parts, dart)
        parts = (
            parts[k + 1 :] + parts[: k + 1]
        )  # now it begins with the leg back to the rim, ends with the one in
        tip = parts[0].curve[0]
        to, at = _place(f"{s['to']}@{s.get('at', 0.5)}")
        i, first, second = _split(parts, to, at)
        a, b = parts[-1].curve[0] - tip, parts[0].curve[-1] - tip
        whole = math.atan2(a[0] * b[1] - a[1] * b[0], a @ b)  # from the incoming rim to the outgoing
        head, tail = [*parts[1:i], first], [second, *parts[i + 1 : -1]]
        # one side of the outline turns with its leg; the centre of the body, or else the longer side, stays
        size = [
            sum(length(p.curve) for p in side) + 99 * any(p.edge == "center" for p in side)
            for side in (head, tail)
        ]
        if size[0] >= size[1]:
            tail = [p.like(blocks.turned(p.curve, tip, whole * share)) for p in tail]
        else:
            head = [p.like(blocks.turned(p.curve, tip, -whole * share)) for p in head]
        rim, new = head[-1].curve[-1], tail[0].curve[0]
        opened = [Part(name + " <", _line(rim, tip)), Part(name + " >", _line(tip, new))]
        if s.get("fill"):
            opened, tail[0] = [], tail[0].like(_chain(_line(rim, new), tail[0].curve))
        if share < 1:
            rest = [
                Part(dart + " <", _line(tail[-1].curve[-1], tip)),
                Part(dart + " >", _line(tip, head[0].curve[0])),
            ]
            if name == dart:
                raise ValueError("只转一部分时，给新的省起个名字（name）")
            ring = [*head, *opened, *tail, *rest]
        else:
            ring = [*head, *opened, *tail]
        self.pieces[s["piece"]] = _joined(ring, true=True)

    def cut(self, s):
        """Two pieces along a line; where it ends in a dart, the dart becomes part of the seam."""
        name, into = s["piece"], s["into"]
        parts, edge = self.get(name), s.get("edge", "cut")
        if len(into) != 2 or not any(into):
            raise ValueError("into 要写两块的名字，不要的那块写 null")
        parts, one = _opened(parts, s["from"], "from *")
        parts, two = _opened(parts, s["to"], "to *")
        k = _dart(parts, one)
        parts = parts[k + 1 :] + parts[: k + 1]
        j = _dart(parts, two)
        p, q = parts[-1].curve[-1], parts[j].curve[-1]
        way = np.vstack([p, *[np.atleast_2d(np.array(t, float)) for t in s.get("through", [])], q])
        way = _curve(way) if len(way) > 2 else _line(p, q)
        ring_a = [*parts[1:j], Part(edge, _smooth(_chain(parts[j].curve, way[::-1], parts[0].curve)))]
        ring_b = [*parts[j + 2 : -1], Part(edge, _smooth(_chain(parts[-1].curve, way, parts[j + 1].curve)))]
        for new, ring in zip(into, (ring_b, ring_a), strict=True):
            if not new:
                self._thrown(name, ring_a if ring is ring_b else ring_b, ring)
        info = self.info.pop(name)
        del self.pieces[name]
        # the first name is the piece on the left as one looks along the line
        for new, ring in zip(into, (ring_b, ring_a), strict=True):
            if new:
                if new in self.pieces:
                    raise ValueError(f"板片 {new} 已经有了")
                self.pieces[new], self.info[new] = _joined(ring), dict(info)
                for part in self.pieces[new]:
                    if part.home is None and part.edge == edge:
                        part.home = (new, edge)
        if all(into):
            self.seams.append([f"{n}.{edge}" for n in into])
            self.facing.add(tuple(self.seams[-1]))

    def _thrown(self, name, rest, gone):
        """What was sewn to a part that is cut away is sewn only along what is left."""
        for home in {p.home for p in gone if p.home and p.dart is None}:
            others = [p for n, parts in self.pieces.items() if n != name for p in parts if p.home == home]
            row = sorted([(p.at, k, p) for k, p in enumerate([*gone, *rest, *others]) if p.home == home])
            ends = np.r_[0, np.cumsum([length(p.curve) for *_, p in row])]
            left = [k for k, (_, at, _) in enumerate(row) if at >= len(gone)]
            if not left:
                self.cut_away |= {(n, home[1]) for n in _kin(home[0])}
            else:
                a, b = self.kept.get(home, (0.0, 1.0))
                low, high = ends[left[0]] / ends[-1], ends[left[-1] + 1] / ends[-1]
                self.kept[home] = (a + low * (b - a), a + high * (b - a))

    def _fitted(self, seam):
        """The seam along what both of its edges still have. One that names a stretch is taken as written."""
        homes = [tuple(ref.rsplit(".", 1)) for ref in seam]
        if not any(h in self.kept for h in homes) or any("[" in ref for ref in seam):
            return seam
        (a, b), (c, d) = (self.kept.get(h, (0.0, 1.0)) for h in homes)
        turned = tuple(seam) in self.facing
        low, high = max(a, 1 - d if turned else c), min(b, 1 - c if turned else d)
        if high - low < 0.01:
            return None
        out = []
        for ref, (x, y), turn in zip(seam, ((a, b), (c, d)), (False, turned), strict=True):
            p, q = (1 - high, 1 - low) if turn else (low, high)
            p, q = max((p - x) / (y - x), 0.0), min((q - x) / (y - x), 1.0)
            out.append(ref if p < 0.002 and q > 0.998 else f"{ref}[{p:.6f}:{q:.6f}]")
        return out

    def spread(self, s):
        """Slashed from one edge to the other and opened by `top` and `bottom` in all, evenly."""
        parts = self.get(s["piece"])
        n = int(s.get("cuts", 12))
        i, j = _only(parts, s["from"]), _only(parts, s["to"])
        self.pieces[s["piece"]] = _slashed(
            parts, i, j, [(k + 0.5) / n for k in range(n)], s.get("top", 0.0) / n, s.get("bottom", 0.0) / n
        )[0]

    def pleats(self, s):
        """Tucks along an edge, evenly set, each sewn shut there; the cloth in them opens towards `to`."""
        name, edge = s["piece"], s["edge"]
        parts, n, deep = self.get(name), int(s["count"]), float(s["deep"])
        at = [(k + 0.5) / n for k in range(n)]
        parts, cuts = _slashed(parts, _only(parts, edge), _only(parts, s["to"]), at, deep, deep, tucks=True)
        self.pieces[name] = parts
        self.marks.setdefault(name, []).extend(cuts)

    def unfold(self, s):
        """Both halves in one piece: the centre is a fold, not a seam."""
        old, new = s["piece"], s["into"]
        parts, fold = self.get(old), s.get("edge", "center")
        k = _only(parts, fold)
        folded = parts[k].home or (old, fold)
        parts = parts[k + 1 :] + parts[:k]
        line = np.array([parts[-1].curve[-1], parts[0].curve[0]])
        if np.abs(line[:, 0]).max() > 1e-6 or np.abs(self.get(old)[k].curve[:, 0]).max() > 1e-6:
            raise ValueError(
                f"{old}.{fold} 不是 x = 0 上的直线，不能对折裁；后背先用 darts 把 center back 设成 0"
            )
        if not old.endswith("*"):
            raise ValueError("unfold 用在左右成对的板片上（名字带 *）")
        info = self.info.pop(old)
        del self.pieces[old]
        left, right = [], []
        for p in parts:
            home = p.home or (old, p.edge)
            also = [*p.also, *([(old, p.edge)] if home != (old, p.edge) else [])]

            def sided(side, name=_same, home=home, also=also):
                first, *rest = [(_side(n, side), name(e)) for n, e in (home, *also)]
                return first, tuple(rest)

            first, rest = sided("L")
            left.append(Part(_both(p.edge, "L"), p.curve, first, p.at, p.span, rest))
            first, rest = sided("R", blocks._swap)
            mirror = (p.curve * (-1, 1))[::-1]
            right.append(Part(_both(blocks._swap(p.edge), "R"), mirror, first, -p.at - p.span, p.span, rest))
        ring = [*left, *right[::-1]]
        # an edge that meets its mirror image is one edge
        for name in {parts[-1].edge, parts[0].edge}:
            for p in ring:
                if p.edge in (name + " L", name + " R"):
                    p.edge = name
        self.pieces[new], self.info[new] = ring, info
        gone = {_side(f"{n}.{e}", side) for n, e in ((old, fold), folded) for side in "LR"}
        self.seams = [seam for seam in self.seams if not gone & set(seam)]

    # ---- into a pattern
    # --------------------------------------------------------------------------------------

    def resolve(self, data):
        """The pattern with the drafted pieces written out, and where each of the first edges now is."""
        pieces, chains, seams = {}, {}, []

        def note(home, at, span, name, edge):
            """Every side by itself, in the order in which its own outline runs."""
            if "*" not in home[0]:
                chains.setdefault(home, []).append((at, name, edge))
                return
            chains.setdefault((_side(home[0], "L"), home[1]), []).append((at, _side(name, "L"), edge))
            chains.setdefault((_side(home[0], "R"), home[1]), []).append((-at - span, _side(name, "R"), edge))
            chains.setdefault(home, []).append((at, name, edge))

        written = dict(data.get("pieces", {}))
        for name, parts in self.pieces.items():
            count, seen, out = {}, {}, {}
            for p in parts:
                count[p.edge] = count.get(p.edge, 0) + 1
            for k, p in enumerate(parts):
                edge = p.edge
                if count[p.edge] > 1:
                    seen[p.edge] = seen.get(p.edge, 0) + 1
                    edge = f"{p.edge} {seen[p.edge]}"
                    if p.home != (name, p.edge):
                        note((name, p.edge), k, 1, name, edge)
                out[edge] = p.curve.tolist()
                for home in (p.home, *p.also):
                    if home and home != (name, edge):
                        note(home, p.at, p.span, name, edge)
                if p.dart is not None and p.edge.endswith(" <"):
                    seams.append([f"{name}.{edge}", f"{name}.{_mate(edge)}"])
            pieces[name] = {
                **self.info[name],
                "shape": {"kind": "drawn", "edges": out},
                **written.pop(name, {}),
            }
        pieces.update(written)
        chains = {
            f"{piece}.{edge}": [f"{n}.{e}" for _, n, e in dict.fromkeys(sorted(found))]
            for (piece, edge), found in chains.items()
        }
        # a pair of which one half was cut on the fold has no common name for both sides any more
        for key in [k for k in chains if "*" in k]:
            left = chains[key.replace("*", "L", 1)]
            if [r.replace("*", "L", 1) for r in chains[key]] != left:
                del chains[key]
        data = {k: v for k, v in data.items() if k not in ("size", "draft")}
        data["pieces"] = pieces
        data["seams"] = (
            [seam for seam in map(self._fitted, filter(self._left, self.seams)) if seam]
            + seams
            + self.pressed
            + list(data.get("seams", []))
        )
        stages = [list(s) for s in data.get("stages", [])] or [[n for n in written if n not in self.pieces]]
        listed = {n for stage in stages for n in stage}
        rest = [n for n in self.pieces if n not in listed]
        hung = {n: self.info[n]["place"] for n in rest if "above" in self.info[n]["place"]}
        hung = sorted(hung, key=lambda n: "over" in hung[n])  # the stand on the neckline, then its leaf
        stages[0] += [n for n in rest if n not in hung and not self._set_in(n)]
        sleeves = [n for n in self.pieces if n not in listed and self._set_in(n)]
        data["stages"] = [
            s for s in (stages[0], sleeves, *([n] for n in hung), *stages[1:]) if s
        ]  # a sleeve is set into the body
        return data, chains

    def _set_in(self, name):
        return self.info[name]["place"].get("cap", False)

    def _left(self, seam):
        """Whether both edges of a seam are still there: a piece may have been thrown away."""
        try:
            return all(self.lines(ref.partition("[")[0]) for ref in seam)
        except ValueError:
            if any(tuple(ref.partition("[")[0].rsplit(".", 1)) in self.cut_away for ref in seam):
                return False
            raise ValueError(f"缝线 {' - '.join(seam)} 的一边不见了，这是 draft 的错") from None


NECK = ("Front R.neck", "Back R.neck", "Back L.neck", "Front L.neck")
STEPS = ("bodice", "skirt", "sleeve", "band", "collar", "turn", "cut", "spread", "pleats", "unfold")


def resolve(data):
    """(pattern without "draft", chains)."""
    if not data.get("draft"):
        return {k: v for k, v in data.items() if k != "size"}, {}
    work = Draft(data.get("size", {}))
    for k, step in enumerate(data["draft"], 1):
        step = dict(step)
        do = step.pop("do", None)
        if do not in STEPS:
            raise ValueError(f"draft 第 {k} 步：没有 {do} 这种做法，可用 {', '.join(STEPS)}")
        try:
            getattr(work, do)(step)
        except KeyError as error:
            raise ValueError(f"draft 第 {k} 步 {do} 少了 {error}") from None
        except ValueError as error:
            raise ValueError(f"draft 第 {k} 步 {do}：{error}") from None
    return work.resolve(data)


# ---- on outlines
# ---------------------------------------------------------------------------------------------


def _same(edge):
    return edge


def _kin(piece):
    """A pair and its left piece are drawn once."""
    out = {piece, piece.replace("*", "L")}
    return out | {piece[:-1] + "*"} if piece.endswith(("L", "R")) else out


def _side(ref, side):
    return ref.replace("*", side)


def _both(edge, side):
    """ "bust <" of the left half is "bust L <"."""
    return f"{edge[:-2]} {side}{edge[-2:]}" if edge.endswith((" <", " >")) else f"{edge} {side}"


def _mate(edge):
    k = edge.rindex("<")
    return edge[:k] + ">" + edge[k + 1 :]


def _one(refs):
    if isinstance(refs, str):
        return refs
    if len(refs) != 1:
        raise ValueError("前、后袖窿各写一条边；公主线切开以后仍然写原来的名字")
    return refs[0]


def _line(a, b, n=24):
    return np.linspace(a, b, n)


def _dart(parts, name):
    """The place of the leg that goes in."""
    for k, p in enumerate(parts):
        if p.edge == name + " <":
            return k
    raise ValueError(f"没有省 {name}；现有 {sorted({p.dart for p in parts if p.dart})}")


def _only(parts, edge):
    found = [k for k, p in enumerate(parts) if p.edge == edge]
    if not found:
        raise ValueError(f"没有边 {edge}；现有 {list(dict.fromkeys(p.edge for p in parts))}")
    if len(found) > 1:
        raise ValueError(f"边 {edge} 上还有省，先用 turn 把省转走，或用 cut 从省切开")
    return found[0]


def _place(text):
    m = re.fullmatch(r"(.+)@([\d.]+)", text)
    if not m or not 0 < float(m[2]) < 1:
        raise ValueError(f"{text} 要写成 边名@0.4，在 0 和 1 之间")
    return m[1], float(m[2])


def _split(parts, edge, share):
    """The part that holds this share of an edge, cut there. Darts in the edge are not counted."""
    mine = [k for k, p in enumerate(parts) if p.edge == edge]
    if not mine:
        raise ValueError(f"没有边 {edge}；现有 {list(dict.fromkeys(p.edge for p in parts))}")
    mine.sort(key=lambda k: parts[k].at)
    want = share * sum(length(parts[k].curve) for k in mine)
    for k in mine:
        whole = length(parts[k].curve)
        if want < whole or k == mine[-1]:
            break
        want -= whole
    p = parts[k]
    if min(want, whole - want) < 0.002:
        raise ValueError(f"{edge}@{share:g} 正好落在省或边的端点上，挪开一点")
    a, b = _parted(p.curve, want / whole)
    return k, p.share(a, 0, 2), p.share(b, 1, 2)


def _parted(curve, share):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    at = share * d[-1]
    p = np.array([np.interp(at, d, curve[:, k]) for k in (0, 1)])
    k = int(np.searchsorted(d, at))
    a, b = np.vstack([curve[:k], p]), np.vstack([p, curve[k:]])
    return _clean(a), _clean(b)


def _clean(curve):
    keep = np.r_[True, np.linalg.norm(np.diff(curve, axis=0), axis=1) > 1e-7]
    if not keep[-1]:  # the end stays exactly where it is
        curve = np.vstack([curve[keep][:-1], curve[-1]])
        return curve
    return curve[keep]


def _joined(parts, true=False):
    """Neighbours of one edge that meet end to end are one part again, where a dart has been shut; `true`
    rounds
    the corner this leaves, as one does on paper."""
    out = []
    for p in parts:
        last = out[-1] if out else None
        same = last and last.edge == p.edge and last.home == p.home and p.dart is None
        if same and np.linalg.norm(last.curve[-1] - p.curve[0]) < 1e-5:
            curve = np.vstack([last.curve, p.curve[1:]])
            out[-1] = last.like(_smooth(curve, 0.05) if true else curve)
        else:
            out.append(p)
    if len(out) > 1 and out[0].edge == out[-1].edge and out[0].home == out[-1].home and out[0].dart is None:
        curve = np.vstack([out[-1].curve, out[0].curve[1:]])
        out[0] = out[-1].like(_smooth(curve, 0.05) if true else curve)
        out.pop()
    for a, b in zip(out, out[1:] + out[:1], strict=True):  # rounding must not leave the outline open
        b.curve = np.vstack([a.curve[-1], b.curve[1:]])
    return out


def _opened(parts, where, name):
    """The outline with a dart to start from: a real one, or one without width at a place on an edge."""
    if "@" not in where:
        _dart(parts, where)
        return parts, where
    k, a, b = _split(parts, *_place(where))
    p = a.curve[-1]
    none = np.vstack([p, p])
    return [*parts[:k], a, Part(name + " <", none), Part(name + " >", none), b, *parts[k + 1 :]], name


def _chain(*curves):
    return _clean(np.vstack(curves))


def _even(curve, n):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    t = np.linspace(0, d[-1], n)
    return np.c_[np.interp(t, d, curve[:, 0]), np.interp(t, d, curve[:, 1])]


def _smooth(curve, reach=SMOOTH):
    """The corners of a seam rounded, both ends kept."""
    long = length(curve)
    n = max(24, round(long / 0.004))
    c = _even(curve, n)
    r = min(round(reach / 2 / (long / n)), n // 4)
    if r < 1:
        return c
    for _ in range(2):
        wide = np.vstack([2 * c[0] - c[r:0:-1], c, 2 * c[-1] - c[-2 : -r - 2 : -1]])
        total = np.vstack([np.zeros(2), np.cumsum(wide, axis=0)])
        c = np.vstack([c[0], ((total[2 * r + 1 :] - total[: -2 * r - 1]) / (2 * r + 1))[1:-1], c[-1]])
    return c


def _curve(points):
    """A soft line through all the points (Catmull-Rom)."""
    p = np.vstack([2 * points[0] - points[1], points, 2 * points[-1] - points[-2]])
    t = np.linspace(0, 1, 24)[:, None]
    out = [points[:1]]
    for a, b, c, d in zip(p, p[1:], p[2:], p[3:], strict=False):
        q = 0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t**2 + (3 * b - a - 3 * c + d) * t**3)
        out.append(q[1:])
    return np.vstack(out)


def _slashed(parts, i, j, at, top, bottom, tucks=False):
    """The outline cut from part i to part j at the shares `at`, and every cut opened by `top` and
    `bottom`."""
    parts = parts[i:] + parts[:i]
    j = (j - i) % len(parts)
    upper, lower = parts[0], parts[j]
    # part 0 is walked forwards, part j backwards, so that the shares lie opposite each other
    P = [_parted(upper.curve, s) for s in at]
    tops = np.array([a[-1] for a, _ in P])
    lows = np.array([_parted(lower.curve, 1 - s)[0][-1] for s in at])

    def pieces_of(curve, shares):
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
        marks = [0, *(s * d[-1] for s in shares), d[-1]]
        got = []
        for a, b in pairwise(marks):
            t = np.r_[a, d[(d > a + 1e-9) & (d < b - 1e-9)], b]
            got.append(np.c_[np.interp(t, d, curve[:, 0]), np.interp(t, d, curve[:, 1])])
        return got

    turn, shift, moves = np.eye(2), np.zeros(2), [(np.eye(2), np.zeros(2))]
    for p, q in zip(tops, lows, strict=True):
        deep = np.linalg.norm(q - p)
        way = (q - p) / deep
        out = np.array((-way[1], way[0]))  # across the slash, away from the part that stays
        out = out if out @ (upper.curve[-1] - upper.curve[0]) > 0 else -out
        angle = (bottom - top) / deep
        angle = angle if way[0] * out[1] - way[1] * out[0] > 0 else -angle
        c, s = math.cos(angle), math.sin(angle)
        rot = np.array([[c, s], [-s, c]])  # for points as rows
        # first open this slash where it lies, then follow everything opened before it
        local = p @ -rot + p + out * top
        turn, shift = rot @ turn, local @ turn + shift
        moves.append((turn, shift))

    def move(points, k):
        return points @ moves[k][0] + moves[k][1]

    a = [move(c, k) for k, c in enumerate(pieces_of(upper.curve, at))]
    b = [move(c, len(at) - k) for k, c in enumerate(pieces_of(lower.curve, [1 - s for s in at[::-1]]))]
    after = [p.like(move(p.curve, len(at))) for p in parts[1:j]]
    folds = [(a[k][-1], b[len(at) - k][0], a[k + 1][0], b[len(at) - k - 1][-1]) for k in range(len(at))]
    if tucks:
        ring = []
        for k, c in enumerate(a):
            ring.append(upper.share(c, k, len(a)))
            if k < len(at):
                middle = (c[-1] + a[k + 1][0]) / 2
                ring += [
                    Part(f"{upper.edge} pleat {k + 1} <", _line(c[-1], middle)),
                    Part(f"{upper.edge} pleat {k + 1} >", _line(middle, a[k + 1][0])),
                ]
        low = _clean(np.vstack(b))
    else:
        soft = max(0.01, length(upper.curve) / len(at))
        ring = [upper.like(_smooth(_clean(np.vstack(a)), soft))]
        low = _smooth(_clean(np.vstack(b)), max(0.01, length(np.vstack(b)) / len(at)))
    out = _joined([*ring, *after, lower.like(low), *parts[j + 1 :]])
    middle = [p for p in after if p.edge == "center"]
    if middle:  # the centre of the body stays where it is
        rot, shift = moves[-1]
        for p in out:
            p.curve = (p.curve - shift) @ rot.T
        folds = [tuple((q - shift) @ rot.T for q in f) for f in folds]
    return out, folds

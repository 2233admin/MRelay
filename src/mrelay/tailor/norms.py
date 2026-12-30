# SPDX-License-Identifier: GPL-3.0-only
"""What real garments measure. A picture says where a seam runs; it does not say how a thing is sewn or how
much cloth goes into it. That is looked up, not guessed: this table holds what was looked up,
each number with the page it was read on, and compares a pattern with it.

A maker who works on a part that is not here looks for sewing instructions with sizes, and adds the page to
"refs" of the pattern: {"refs": {"Bow": "https://...", "Skirt *": "..."}}. Only sizes are taken over, never
anybody's drawing. No bpy here.
"""

from __future__ import annotations

import fnmatch

import numpy as np

from . import bow
from .curve import length

MAID = "https://dr-cos.com/fp-meid2-lm.html"  # a cosplay maid dress, women's M: every edge in millimetres
HAIRBOW = "https://www.ninalee.co.uk/blogs/blog/" + (
    "how-to-craft-yourself-a-fabulous-hair-bow-free-pattern-download-and-tutorial"
)
BOWTIE = "https://www.theribbonretreat.com/blog/how-to-make-a-bow-tie.html"
SAILOR = "https://www.cosmiccoterie.com/bows/"
TIERS = "https://patternmakerpro.com/academy/docs/pattern-drafting/skirts/tiered-ruffled/"
APRON = "https://swankyemumakes.com/blog/practical-floofy-apron"

# name: (from, to, what it is, how it is sewn or what it was read from, pages)
TABLE = {
    "bow high/wide": (0.36, 0.7, "蝴蝶结高是宽的几倍", "女仆装大结 230/580 毫米，发结 82/215，领结 3/4.5 寸",
                      (MAID, HAIRBOW, BOWTIE)),
    "bow knot/wide": (0.08, 0.24, "中间布条宽是结宽的几倍", "50/580，约 35/215，1/4.5 英寸",
                      (MAID, HAIRBOW, BOWTIE)),
    "bow tight": (0.24, 0.6, "中间收到原高的几倍", "布条一圈 150 毫米绕 230 高的布，115 绕 82 高的",
                  (MAID, HAIRBOW)),
    "bow tail long/wide": (0.6, 1.3, "一条飘带长是结宽的几倍", "605/580；发结 355 对折成两条，结宽 215",
                           (MAID, HAIRBOW)),
    "bow lining": (1, 1, "蝴蝶结要粘衬", "三份做法都粘衬：环的一面，飘带也粘",
                   (MAID, HAIRBOW, SAILOR)),
    "ruffle": (1.5, 3.0, "荷叶边是所缝边的几倍", "围裙 1550/775，肩带 1050/603，层裙 1.5 到 2，很蓬到 3",
               (MAID, TIERS)),
    "gather": (1.25, 3.0, "抽褶的边是对面的几倍", "袖山 1.28，泡泡袖口 1.73，裙腰 1.5 到 2，围裙 2 到 3",
               (MAID, TIERS, APRON)),
    "flared waist": (1.0, 1.15, "扇形裙的腰口是腰的几倍", "扇形裙的蓬松来自下摆：腰口 765 就缝 765",
                     (MAID,)),
    "skirt hem/waist": (1.5, 7.5, "扇形裙下摆是腰口的几倍", "长 450 时下摆 3027/腰 765，约 4 倍", (MAID,)),
    "neck band": (0.02, 0.06, "领座和袖口多高，米", "立领 34 毫米，袖口 35 毫米", (MAID,)),
}  # fmt: skip
SHOWN = 0.02  # a hair outside is no fault


def table():
    """The whole table, for reading."""
    return [
        {"what": k, "from": a, "to": b, "说明": say, "依据": why, "pages": list(pages)}
        for k, (a, b, say, why, pages) in TABLE.items()
    ]


def _bows(data):
    for name, f in (data.get("bows") or {}).items():
        wide = float(f["wide"])
        yield name, "bow high/wide", float(f.get("high", bow.HIGH * wide)) / wide
        yield name, "bow knot/wide", float(f.get("knot", bow.KNOT * wide)) / wide
        yield name, "bow tight", float(f.get("tight", bow.TIGHT))
        yield name, "bow lining", float(bool(f.get("fused", True)))
        tails = f.get("tails")
        if tails is not False:
            long = (tails or {}).get("long", bow.LONG * wide) if isinstance(tails, dict) else bow.LONG * wide
            yield name, "bow tail long/wide", float(long) / wide


def _seams(plan):
    """(piece, edge, how much longer it is than what it is sewn to), whole edges together."""
    longs = {(n, e): length(np.asarray(c)) for n, edges in plan.outline.items() for e, c in edges}
    longs |= {(n, e): length(np.asarray(c)) for n, lines in plan.lines.items() for e, c in lines}
    total = {}
    for one, two in plan.seams:
        for a, b in ((one, two), (two, one)):
            if (a[0], a[1]) in longs and (b[0], b[1]) in longs and a[0] != b[0]:
                own, other = (longs[r[0], r[1]] * abs(r[3] - r[2]) for r in (a, b))
                edge = a[1].rstrip("0123456789").rstrip()  # "waist 1", "waist 2": one edge that a cut parted
                got = total.setdefault((a[0], edge), [0.0, 0.0])
                got[0] += own
                got[1] += other
    return {k: x / y for k, (x, y) in total.items() if y}


def _measured(plan):
    data = plan.data
    yield from _bows(data)
    ruffles = set(data.get("frills") or {})
    bows = tuple(data.get("bows") or {})
    for (name, edge), ratio in _seams(plan).items():
        plain = name[:-2] + " *" if name[-2:] in (" L", " R") else name
        if plain in ruffles or name in ruffles:
            if edge == "bottom":
                yield name, "ruffle", ratio
        elif name.startswith(bows) and bows:
            continue
        elif edge == "waist" and plan.info[name].get("shape", {}).get("kind") == "sector":
            yield name, "flared waist", ratio
            edges = dict(plan.outline[name])
            yield name, "skirt hem/waist", length(edges["hem"]) / (length(edges["waist"]) / max(ratio, 1))
        elif ratio > 1.14:
            yield name, "gather", ratio


def compare(plan):
    """What lies outside what real garments measure: [{piece, what, is, from, to, why, pages}]."""
    found, seen = [], set()
    for piece, what, value in _measured(plan):
        a, b, say, why, pages = TABLE[what]
        plain = piece[:-2] + " *" if piece[-2:] in (" L", " R") else piece
        if a - SHOWN <= value <= b + SHOWN or (plain, what) in seen:
            continue
        seen.add((plain, what))
        found.append(
            {
                "piece": plain,
                "what": say,
                "is": round(value, 2),
                "from": a,
                "to": b,
                "why": why,
                "pages": list(pages),
            }
        )
    return found


def unread(plan):
    """Parts nobody named a source for, left and right as one; what the table above holds has one."""
    data = plan.data
    refs = list(data.get("refs") or {})
    held = [*(f"{n}*" for n in data.get("bows") or {}), *(data.get("frills") or {})]
    out = []
    for name in plan.outline:
        plain = name[:-2] + " *" if name[-2:] in (" L", " R") else name
        if plain not in out and not any(
            fnmatch.fnmatchcase(name, r) or fnmatch.fnmatchcase(plain, r) for r in refs + held
        ):
            out.append(plain)
    return out

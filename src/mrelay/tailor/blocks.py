# SPDX-License-Identifier: GPL-3.0-only
"""Basic blocks drafted from body measurements, as a pattern maker does before any design.

The bodice is the adult women's block of Bunka Fashion College (1999) with its published formulas; the sleeve
is drafted from the armholes it is set into; the skirt is the usual darted block. All in centimetres here:
the formulas are. Every piece is the wearer's left half as seen from the front, its centre at x = 0, the
waist at
y = 0, the outline counter-clockwise: [(edge, curve), ...]. A dart called "bust" is the two edges "bust <" and
"bust >", from the rim to the tip and back. No bpy here.
"""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from .curve import bezier, length

# where the Bunka block takes in the waist, in shares of the whole: front, side front, side seam, back
# side, back,
# centre back
STEEP = np.array((0.75, 1.25))  # how the sleeve cap falls half-way down, against its chord
# metres wider from armhole to armhole or point to point, and longer from shoulder to waist
FIT = {"chest": 0.0, "back": 0.0, "shoulder": 0.0, "neck": 0.0, "long": 0.0}
ARMHOLE = 0.135  # metres an armhole is longer than the upper arm is round, at least
CUP = 12.5  # bust over under bust of the figures the formulas were made for, a B cup, in cm
WAIST = {
    "front": 0.14,
    "side front": 0.15,
    "side": 0.11,
    "side back": 0.35,
    "back": 0.18,
    "center back": 0.07,
}


def line(*points):
    return np.vstack([bezier([a, b], 24)[bool(k) :] for k, (a, b) in enumerate(pairwise(points))])


def turned(points, about, angle):
    c, s = math.cos(angle), math.sin(angle)
    return (np.asarray(points, float) - about) @ np.array([[c, s], [-s, c]]) + about


def _need(size, *names):
    missing = [n for n in names if n not in size]
    if missing:
        raise ValueError(f"size 里少了 {', '.join(missing)}；用 tailor.measure 量出来的 size")
    return [100 * float(size[n]) for n in names]


def _with_darts(start, end, darts):
    """The waist from x = start to x = end, with darts [(name, middle, width, tip)]."""
    out, x = [], start
    for name, middle, wide, tip in sorted(darts, key=lambda d: d[1]):
        a, b = middle - wide / 2, middle + wide / 2
        if a < x + 0.8 or b > end - 0.8:
            raise ValueError(f"省 {name} 和旁边的省或边挤在一起，把 darts 里的分配改小")
        out += [
            ("waist", line((x, 0), (a, 0))),
            (name + " <", line((a, 0), tip)),
            (name + " >", line(tip, (b, 0))),
        ]
        x = b
    return [*out, ("waist", line((x, 0), (end, 0)))]


def bodice(size, ease=0.12, waist_ease=0.06, darts=None, fit=None):
    """{"front": edges, "back": edges}. `ease` and `waist_ease` go all round; `darts` changes WAIST, `fit` the
    measures of FIT, as after a fitting."""
    fit = {**FIT, **(fit or {})}
    if set(fit) != set(FIT) or max(map(abs, fit.values())) > 0.06:
        raise ValueError(f"fit 可用 {sorted(FIT)}，每项不超过 0.06 米")
    size = {k: float(v) + fit["long"] if k in ("back length", "front length") else v for k, v in size.items()}
    made = _bodice(size, ease, waist_ease, darts, fit, 0.0)
    if "upper arm" in size:  # an armhole an arm goes through and can be lifted in; else it is cut deeper
        want = float(size["upper arm"]) + ARMHOLE
        for deeper in np.arange(0.0, 4.1, 0.25):
            made = _bodice(size, ease, waist_ease, darts, fit, deeper)
            if sum(length(c) for half in made.values() for e, c in half if e == "armhole") >= want:
                break
    return made


def _bodice(size, ease, waist_ease, darts, fit, deeper):
    B, W, L = _need(size, "bust", "waist", "back length")
    e, we = 50 * ease, 50 * waist_ease
    if not 70 <= B <= 130:
        raise ValueError("胸围要在 70 到 130 厘米之间，这套公式才成立")
    share = {**WAIST, **(darts or {})}
    if set(share) != set(WAIST):
        raise ValueError(f"darts 可用 {sorted(WAIST)}")
    # The formulas read the whole frame off the bust, for the cup they were made for. A fuller one is not a
    # wider back: draft for the frame, then give the bust its cloth ("full bust adjustment").
    F = min(B, 100 * float(size["under bust"]) + CUP) if "under bust" in size else B
    full = (B - F) / 2
    whole = B / 2 + e
    # broad shoulders over a narrow ribcage: back, chest and neck go by them, else the armholes stay open
    frame = max(F, min(8 * (50 * float(size.get("back width", 0))) - 59.2, 1.25 * F))
    back_width, chest = frame / 8 + 7.4 + 50 * fit["back"], frame / 8 + 6.2 + 50 * fit["chest"]
    bl = L - (F / 12 + 13.7)  # the bust line
    neck = frame / 24 + 3.4 + 50 * fit["neck"]
    # from the centre front: where the front armhole turns
    corner = max(F / 8 + 6.2 + 50 * fit["chest"] + F / 32 + full, chest + 2)
    side = (back_width + whole - corner) / 2  # from the centre back
    if "front bust" in size:  # a full bust needs its width in front, not half of the girth on either side
        side = B / 2 - 50 * float(size["front bust"]) + e / 2
        side = min(max(side, back_width + 3.5), whole - corner - 3.5)
    if whole - side < corner + 0.5 or side < back_width + 0.5:
        raise ValueError(f"松量 {ease * 100:.0f} 厘米太小，袖窿底没有宽度了")
    blade = L - 8
    g = (blade + bl) / 2 - 0.5
    total = whole - full - (W / 2 + we)
    if total < 0:
        raise ValueError("腰比胸大，这个原型不适用")
    take = {k: total * v / sum(share.values()) for k, v in share.items()}
    take["front"] += 0.6 * full
    take["side front"] += 0.4 * full

    # front
    top = bl + F / 5 + 8.3
    more = 0.0
    if "front length" in size:  # a fuller bust than the formula's: that much longer, and into the bust dart
        more = min(max(100 * float(size["front length"]) - math.hypot(top, 0.35 * neck), 0.0), 6.0)
        top += more
    apex = np.array((chest / 2 + 0.7, bl))
    if "bust points" in size:  # where hers are, within what the block can bear
        apex[0] = min(max(50 * float(size["bust points"]), 0.4 * chest), chest - 4)
    snp = np.array((neck, top))
    slope = np.array((math.cos(math.radians(22)), -math.sin(math.radians(22))))
    tip = snp + slope * ((chest - neck + 50 * (fit["shoulder"] - fit["chest"])) / slope[0] + 1.8)
    low = np.array((corner, g))
    reach = np.linalg.norm(low - apex)
    angle = math.radians(F / 4 - 2.5) + more / reach
    if full:  # so far that the armhole above the dart is where it was
        rise = math.atan2(*(low - apex)[::-1])
        angle = min(max(angle, math.acos((chest + 0.8 - apex[0]) / reach) - rise), math.radians(45))
    up = turned(low, apex, angle)
    under = np.array((whole - side, bl - deeper))
    knee = 0.62
    lower = bezier(
        [
            under,
            (under[0] - knee * (under[0] - corner), under[1]),
            (corner, under[1] + (1 - knee) * (g - under[1])),
            low,
        ]
    )
    chest_x = min(chest, tip[0] - 0.6)
    upper = bezier([up, (chest_x - 0.1, up[1] + 0.35 * (tip[1] - up[1])), (chest_x, tip[1] - 4.5), tip])
    fnp = np.array((0.0, top - neck - 0.5))
    waist = [("front", apex[0], take["front"], (apex[0], bl - 2.5))]
    if take["side front"] > 0.2:
        waist.append(("side front", corner - 1.5, take["side front"], (corner - 1.5, bl - 1.0)))
    end = whole - side - take["side"] / 2
    front = [
        *_with_darts(0.0, end, [d for d in waist if d[2] > 0.2]),
        ("side", line((end, 0), under)),
        ("armhole", lower), ("bust <", line(low, apex)), ("bust >", line(apex, up)), ("armhole", upper),
        ("shoulder", line(tip, snp)),
        ("neck", bezier([snp, snp - (0.3, 0.62 * (snp - fnp)[1]), np.add(fnp, (0.6 * neck, 0)), fnp])),
        ("center", line(fnp, (0, 0))),
    ]  # fmt: skip

    # back
    wide = neck + 0.2
    snp = np.array((wide, L + wide / 3))
    slope = np.array((math.cos(math.radians(18)), -math.sin(math.radians(18))))
    dart = max(F / 32 - 0.8, 0.0)
    seam = length(front[-3][1])
    tip = snp + slope * (seam + dart)
    blade_tip = np.array((back_width / 2 + 1, blade))
    first = (blade_tip[0] - snp[0]) / slope[0] + 1.5
    a, b = snp + slope * first, snp + slope * (first + dart)
    under = np.array((side, bl - deeper))
    joint = np.array((back_width, (g + blade) / 2))
    lower = bezier(
        [
            under,
            (under[0] - knee * (under[0] - back_width), under[1]),
            (back_width, under[1] + 0.3 * (joint[1] - under[1])),
            joint,
        ]
    )
    upper = bezier([joint, (back_width, joint[1] + 0.45 * (tip[1] - joint[1])), tip - (0.9, 3.0), tip])
    waist = [
        ("back", blade_tip[0] - 0.5, take["back"], (blade_tip[0] - 0.5, bl + 2)),
        (
            "side back",
            min(back_width + 1, side - 1 - take["side back"] / 2 - take["side"] / 2),
            take["side back"],
            (back_width + 0.1, bl + 2.0),
        ),
    ]
    cb = take["center back"]
    back = [
        *_with_darts(cb, side - take["side"] / 2, [d for d in waist if d[2] > 0.2]),
        ("side", line((side - take["side"] / 2, 0), under)),
        ("armhole", np.vstack([lower, upper[1:]])),
        ("shoulder", line(tip, b)), ("blade <", line(b, blade_tip)), ("blade >", line(blade_tip, a)),
        ("shoulder", line(a, snp)),
        ("neck", bezier([snp, (wide * 0.85, L + 0.3), (wide * 0.5, L), (0, L)])),
        ("center", np.vstack([line((0, L), (0, blade)), line((0, blade), (cb, 0))[1:]])),
    ]  # fmt: skip
    return {"front": _metres(front), "back": _metres(back)}


def _metres(edges):
    return [(n, np.asarray(c) / 100) for n, c in edges]


def sleeve(size, front, back, ease=0.04, cuff=None, long=None, cap=None):
    """A one-piece sleeve for armholes of these lengths, the shoulder at x = 0, y = 0 at the wrist. The cap is
    as high as the armholes and the upper arm allow (or `cap`), and its curve longer than them by exactly the
    share `ease`."""
    arm, wrist = _need(size, "arm length", "wrist")
    front, back = 100 * front, 100 * back
    arm = 100 * long if long else arm
    cuff = 100 * cuff if cuff else wrist + 4
    high = 100 * cap if cap else 0.3 * (front + back)  # a shirt or dress; 0.36 for a coat worn arms down
    if not cap and "upper arm" in size:  # room to bend and lift the arm goes before a high cap
        wide = 100 * float(size["upper arm"]) + 4.5
        if wide > 0.97 * (front + back):
            raise ValueError(
                f"袖窿一圈 {front + back:.0f} 厘米，装不下 {wide:.0f} 厘米的袖肥；上衣的 ease 加大"
            )
        while high > 4 and math.sqrt(front**2 - high**2) + math.sqrt(back**2 - high**2) < wide:
            high -= 0.1
    if high >= 0.92 * min(front, back):
        raise ValueError("袖山太高，cap 改小")
    f, b = math.sqrt(front**2 - high**2), math.sqrt(back**2 - high**2)
    base = arm - high
    if base < 1:
        raise ValueError("袖子比袖山还短，用 cap 或 long 调")

    def side(end, hollow, want):
        """From the crown to the underarm, level at both, as long as its armhole and the ease."""
        crown, end = np.array((0.0, arm)), np.array((end, base))
        turn = (crown + end) / 2
        way = end - crown

        def curve(k):
            top = bezier([crown, np.add(crown, (0.3 * k * way[0], 0)), turn - 0.2 * k * way * STEEP, turn])
            low = bezier([turn, turn + 0.2 * k * way * STEEP, end - (hollow * k * way[0], 0), end])
            return np.vstack([top, low[1:]])

        few, much = 0.0, 3.0
        for _ in range(50):
            k = (few + much) / 2
            few, much = (k, much) if length(curve(k)) < want else (few, k)
        if not 0.2 < k < 2.9:
            raise ValueError(f"袖山弧线凑不到 {want:.1f} 厘米，换 ease（一般 0.02 到 0.06）")
        return curve(k)

    ahead, behind = side(f, 0.3, front * (1 + ease)), side(-b, 0.24, back * (1 + ease))
    half = cuff / 2
    if half > min(f, b) * 1.6:
        raise ValueError("袖口比袖肥大太多：先用正常袖口，再用 spread 展开")
    middle = (b - f) / 2  # so that the two edges under the arm are as long as each other
    # the outline is seen from outside; on the wearer's left arm the front lies on the left
    return _metres(
        [
            ("cuff", line((middle - half, 0), (middle + half, 0))),
            ("under back", line((middle + half, 0), (b, base))),
            ("cap back", (behind * (-1, 1))[::-1]),
            ("cap front", ahead * (-1, 1)),
            ("under front", line((-f, base), (middle - half, 0))),
        ]
    )


def skirt(size, long=0.5, ease=0.04, waist_ease=0.01, flare=0.0, waists=None):
    """{"front", "back"}: halves, the waist at y = 0, two darts a quarter at most; `flare` widens each side
    hem, `waists` are the lengths the front and the back waist must have."""
    W, H = _need(size, "waist", "hip")
    depth = 100 * float(size.get("hip depth", 0.19))
    long = 100 * long
    out = {}
    for name, more, tips in (("front", 0.5, (9.0, 10.0)), ("back", -0.5, (12.5, 11.0))):
        hip = H / 4 + 25 * ease + more
        waist = W / 4 + 25 * waist_ease + more
        if waists:  # as long as what it is sewn to
            waist = 100 * waists[name == "back"]
        spare = hip - waist
        if spare < 0:
            raise ValueError("腰比臀大，这个裙原型不适用")
        at_side = spare / 3
        n = 1 if spare - at_side < 3 else 2
        wide = (spare - at_side) / n
        end = hip - at_side
        middles = [end * (k + 1) / (n + 1) for k in range(n)]
        middles[0] = max(middles[0], 6.5) if n == 2 else middles[0]
        darts = [
            (f"{name} {k + 1}", x, wide, (x, -t)) for k, (x, t) in enumerate(zip(middles, tips, strict=False))
        ]
        waistline = [
            (e, c + np.c_[0 * c[:, 0], 0.9 * (np.clip(c[:, 0] / end, 0, 1)) ** 2 * (c[:, 1] > -0.01)])
            for e, c in _with_darts(0.0, end, darts)
        ]
        # the waist rises to the side; the dart rims rise with it
        for k, (e, c) in enumerate(waistline):
            if e.endswith(" <"):
                waistline[k] = (e, line(waistline[k - 1][1][-1], c[-1]))
            elif e.endswith(" >"):
                waistline[k] = (e, line(c[0], waistline[k + 1][1][0]))
        up = waistline[-1][1][-1]
        hem = (hip + 100 * flare, -long)
        if long > depth:
            side = [hem, (hip, -depth)]
            curve = bezier(
                [
                    (hip, -depth),
                    (hip - 0.45 * depth * 100 * flare / (long - depth), -depth * 0.55),
                    np.add(up, (0.25 * at_side, -depth * 0.25)),
                    up,
                ]
            )
            side = np.vstack([line(*side), curve[1:]])
        else:
            side = line(hem, up)
        ring = [("hem", line((0, -long), hem)), ("side", side)]
        ring += [(_swap(e), c[::-1]) for e, c in reversed(waistline)]
        out[name] = _metres([*ring, ("center", line((0, 0), (0, -long)))])
    return out


def _swap(edge):
    return edge[:-1] + {"<": ">", ">": "<"}[edge[-1]] if edge[-1] in "<>" else edge


def band(long, high, rise=0.0):
    """A strip `long` along its lower edge; `rise` lifts both ends, as a collar stand hugs the neck."""
    a = long / 2
    if abs(rise) < 1e-4:
        return [
            ("bottom", bezier([(-a, 0), (a, 0)], 60)), ("end 1", bezier([(a, 0), (a, high)], 12)),
            ("top", bezier([(a, high), (-a, high)], 60)), ("end 2", bezier([(-a, high), (-a, 0)], 12)),
        ]  # fmt: skip
    turn = 4 * rise / long  # half the angle of an arc whose ends stand `rise` above its middle
    r = long / (2 * turn)
    t = np.linspace(-turn, turn, 60)

    def arc(q, t):
        return np.c_[q * np.sin(t), r - q * np.cos(t)]

    low, top = arc(r, t), arc(r - high, t[::-1])
    return [
        ("bottom", low),
        ("end 1", bezier([low[-1], top[0]], 12)),
        ("top", top),
        ("end 2", bezier([top[-1], low[0]], 12)),
    ]


def collar(long, stand=0.03, fall=0.045, point=0.03):
    """(stand, leaf) of a shirt collar for a neckline `long`. The stand rises to the front by 12 mm and so
    leans to the neck; the leaf bends more, which makes its outer edge long enough to lie over the stand."""
    if not 0.01 <= stand <= 0.07:
        raise ValueError("stand 要在 0.01 到 0.07 米")
    if fall and not stand + 0.005 <= fall <= 0.12:
        raise ValueError("fall 至少比 stand 大 0.005 米，才盖得住领座；只要立领就写 0")
    if not 0 <= point <= 0.08:
        raise ValueError("point 要在 0 到 0.08 米")

    low, top = _bent(long, stand, 0.012)
    size = long / length(low)
    low, top = low * size, top * size  # the lower edge is the one that has to fit
    foot = [("bottom", low), ("end 1", bezier([low[-1], top[0]], 12)), ("top", top)]
    foot.append(("end 2", bezier([top[-1], low[0]], 12)))
    return foot, leaf(length(top), fall, point) if fall else None


def _bent(inner, deep, rise):
    turn = 4 * rise / inner  # half the angle: the middle of the arc stands `rise` off its ends
    r, t = inner / (2 * turn), np.linspace(-turn, turn, 60)
    way = np.c_[np.sin(t), -np.cos(t)]
    return (r + deep) * way, r * way[::-1]


def leaf(inner, high, point=0.03):
    """The part of a collar that is turned down, `inner` long where it is sewn to the stand."""
    low, top = _bent(inner, high, 0.022)
    if point:  # from the shoulder on the outer edge draws out into the tip
        k = 45
        on = low[k] - low[k - 1]
        on /= np.linalg.norm(on)
        past = low[-1] - low[-2]
        past /= np.linalg.norm(past)
        tip = low[-1] + point * (past * 0.75 + (past[1], -past[0]) * np.array(0.65))
        far = np.linalg.norm(tip - low[k]) / 3
        side = bezier([low[k], low[k] + on * far, tip - past * far, tip], 30)
        low = np.vstack([side[::-1] * (-1, 1), low[len(low) - k : k], side])
    return [
        ("outer", low), ("end 1", bezier([low[-1], top[0]], 16)), ("inner", top),
        ("end 2", bezier([top[-1], low[0]], 16)),
    ]  # fmt: skip

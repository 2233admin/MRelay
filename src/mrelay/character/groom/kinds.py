# SPDX-License-Identifier: GPL-3.0-or-later
"""Hair taken apart by size before anything is judged: big masses, locks, stray hairs, and the dark hair that lies
behind. The same is done to a drawing and to a model seen from the same side, so that a character of whom there is
only a drawing can be measured too, and what is wrong has a name: too few masses, too many strays, tips that shake.

Both come as (hair, line, light) at `FINE` pixels to a head: `drawn` reads them from a picture, `modelled` from a mesh.
"""

import numpy as np

from . import gauge
from .picked import calm, coloured, edges, grown, inked, inside, opened, patched, resized, soft
from .qinglong.qa_lib.cv import image_ops

FINE = gauge.FINE
STRAY, MASS = 0.045, 0.13  # how wide, in heads: below the one it is a stray hair, above the other a mass
DARK = 0.13  # how much darker than the lit hair of the same height the hair behind is


def pieces(mask, least):
    """The separate pieces of a mask, those of at least `least` pixels: a picture of numbers from 1, and how many."""
    names, many = image_ops.label_components(mask, conn8=True, use_scipy=False)
    names = np.asarray(names)
    size = np.bincount(names.ravel(), minlength=many + 1)
    size[0] = 0
    keep = np.nonzero(size >= least)[0]
    new = np.zeros(len(size), int)
    new[keep] = np.arange(1, len(keep) + 1)
    return new[names], len(keep)


def _long(names, many):
    """The length of every piece, by its corners."""
    y, x = np.nonzero(names)
    k, out = names[y, x], np.zeros(many + 1)
    for way in np.linspace(0, np.pi, 8, endpoint=False):
        s = x * np.cos(way) + y * np.sin(way)
        lo, hi = np.full(many + 1, np.inf), np.full(many + 1, -np.inf)
        np.minimum.at(lo, k, s)
        np.maximum.at(hi, k, s)
        out[1:] = np.maximum(out[1:], (hi - lo)[1:])
    return out / FINE


def shake(hair):
    """How much the outline trembles: how far it swings, in thousandths of a head, to both sides of the curve it follows
    over a tenth of a head. The sharp turn at a tip is no trembling and is left out."""
    got = []
    for line in edges(hair):
        if len(line) < FINE:
            break
        fine, wide = calm(line, 4, 2), calm(line, round(0.05 * FINE), 2)
        way = np.gradient(wide, axis=0)
        speed = np.linalg.norm(way, axis=1)
        off = np.abs(np.cross(np.c_[way, 0 * speed], np.c_[fine - wide, 0 * speed])[:, 2]) / np.maximum(
            speed, 1e-6
        )
        got.append(off[speed > 0.6])
    return round(float(np.sqrt(np.mean(np.concatenate(got) ** 2)) / FINE * 1000), 1) if got else 0.0


def apart(hair, line, light=None):
    """{name: mask} of the masses, the locks, the strays and the dark hair, and the numbers of each: which share of the
    hair it is, how many there are, how long they are in the middle."""
    free = hair & ~line
    least = round(0.0006 * FINE * FINE)
    big = opened(free, round(MASS / 2 * FINE))
    lock = opened(free & ~big, round(STRAY / 2 * FINE))
    rest, many = pieces(free & ~grown(big | lock, 3), 4)
    long = _long(rest, many)
    size = np.bincount(rest.ravel(), minlength=many + 1) / FINE**2
    thin = (long > 0.12) & (size < 0.3 * long**2)  # a corner that is left over is no hair
    stray = thin[rest] & (rest > 0)
    kinds = {"masses": big, "locks": lock & ~stray, "strays": stray}
    whole, said = max(hair.sum(), 1), {}
    for name, mask in kinds.items():
        names, count = pieces(mask, least if name != "strays" else 4)
        long = _long(names, count)[1:]
        said[name] = {
            "share": round(float(mask.sum() / whole), 3),
            "many": count,
            "long": round(float(np.median(long)), 2) if count else 0.0,
        }
    if light is not None:
        kinds["dark"] = dark(hair, line, light)
        said["dark"] = {"share": round(float(kinds["dark"].sum() / whole), 3)}
    said["shake"] = shake(hair)
    return kinds, said


def dark(hair, line, light):
    """The hair behind: darker than what is lit at the same height, and wide enough not to be a stroke."""
    out, n = np.zeros_like(hair), len(hair)
    free = hair & ~line
    for top in range(0, n, 8):
        rows = slice(max(0, top - 24), top + 32)
        there = light[rows][free[rows]]
        if len(there) > 60:
            out[top : top + 8] = light[top : top + 8] < np.percentile(there, 70) - DARK
    return opened(soft((out & hair).astype(float), 2, 1) > 0.5, round(0.02 * FINE)) & hair


# ---------------------------------------------------------------- where the three pictures come from
def drawn(rgb, box, crown, chin, hair, other, without=()):
    """Hair, lines and light of a drawing. `box`: x0, y0, x1, y1 of the figure; `crown` and `chin`: their rows; `hair`,
    `other`: colours; `without`: polygons that are something else. Rows count from the crown, as wide as the box."""
    rgb = np.asarray(rgb, float)[box[1] : box[3], box[0] : box[2], :3]
    rgb = rgb / 255 if rgb.max() > 1.5 else rgb
    k = FINE / (chin - crown)
    pic = resized(rgb, k)
    hair, other = ([np.asarray(c, float) / (255 if np.max(c) > 1.5 else 1) for c in q] for q in (hair, other))
    near, grey = coloured(pic, hair, other), pic.mean(2)
    ink = inked(grey, near, 4, 0.12)
    mask = opened(patched(soft((near | (ink > 0.6)).astype(float), 1, 1) > 0.5, 4), 1)
    out = np.zeros_like(mask)
    for poly in without:
        out |= inside((np.asarray(poly, float) - [box[0], box[1]]) * k, mask.shape)
    names, _ = pieces(mask & ~out, round(0.01 * FINE * FINE))
    return (names > 0), (ink > 0.45) & (names > 0), grey


def modelled(p, t, turn, pitch=0.0):
    """The same of a mesh. A line is drawn where something lies behind, on the nearer side of the step; a fold is none:
    set so, a finished head of hair comes out of its mesh the way it comes out of its drawing."""
    seen, depth, normal = gauge.see(p, t, turn, pitch)
    line = np.zeros_like(seen)
    for axis in (0, 1):
        lean = np.abs(normal[..., 1 - axis]) / np.maximum(normal[..., 2], 0.05) / FINE
        lean = gauge.STEP + 1.5 * np.maximum(lean, np.roll(lean, 1, axis))
        near, off = np.roll(seen, 1, axis) & seen, np.roll(depth, 1, axis) - depth
        line |= np.roll(near & (off > lean), -1, axis) | (near & (off < -lean))
    return seen, line, None

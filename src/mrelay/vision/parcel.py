# SPDX-License-Identifier: GPL-3.0-only
"""One frame and one set of names for the parts of a character, whatever pictures they were cut out of, and
the way back to where each of them was. No bpy.

The frame: the figure is one high. `up` runs from the ground (0) to the top of the figure (1), `across` from
the middle of the figure to the right of the picture. Left and right in a name are the character's own."""

from __future__ import annotations

import numpy as np

from . import pixels, stack
from .same import shrunk

VIEWS = {"front": "正面", "front45": "45度", "left": "左侧", "back": "背面", "right": "右侧"}
PARTS = {
    "headwear": "头饰",
    "hair_ahoge": "呆毛",
    "hair_front": "前发",
    "hair_side": "鬓发",
    "hair_bun": "丸子",
    "hair_braid": "辫子",
    "hair_tail": "马尾",
    "hair_back": "后发",
    "ear": "兽耳",
    "horn": "角",
    "earring": "耳环",
    "head": "头",
    "neckwear": "领饰",
    "body": "皮肤",
    "hand": "手",
    "glove": "手套",
    "sleeve": "袖子",
    "top": "上衣",
    "belt": "腰带",
    "apron": "围裙",
    "skirt": "裙子",
    "trousers": "裤子",
    "cape": "披风",
    "leg": "腿",
    "sock": "袜子",
    "shoe": "鞋",
    "tail": "尾巴",
    "wing": "翅膀",
    "prop": "道具",
    "ornament": "配饰",
}
PAIRS = {
    "hair_side",
    "hair_bun",
    "ear",
    "horn",
    "earring",
    "hand",
    "glove",
    "sleeve",
    "leg",
    "sock",
    "shoe",
    "wing",
}
HIGH = 1600  # pixels from the ground to the top of the figure in every normalised picture
CLOSE = 1024  # pixels along each side of a close-up: every part fills one, however small it is drawn
RIM = 0.03  # of a close-up stays free on every side
SPECK = 0.01  # of a layer: smaller loose bits go with the side they are on
LEVEL = 0.03  # of the height of the figure: views that differ by more than this do not show the same thing


def part(name):
    """The id of a part out of its id or its Chinese name; an own kind is `prop_...`."""
    for ident, label in PARTS.items():
        if name in (ident, label):
            return ident
    if name[-2:] in ("_L", "_R") and part(name[:-2]) in PAIRS:
        return part(name[:-2]) + name[-2:]
    if name.split("_")[0] in PARTS and name.isascii() and name.replace("_", "").isalnum() and name.islower():
        return name
    known = "、".join(f"{v}={k}" for k, v in PARTS.items())
    raise ValueError(f"没有叫“{name}”的零件。用这些：{known}")


def view(name):
    for ident, label in VIEWS.items():
        if name in (ident, label):
            return ident
    raise ValueError(f"没有叫“{name}”的视图。用这些：{'、'.join(VIEWS.values())}")


def label(name):
    """The Chinese name of a part, its side along with it."""
    side = {"_L": "左", "_R": "右"}.get(name[-2:], "")
    kind = name[:-2] if side else name
    return side + PARTS.get(kind, PARTS.get(kind.split("_")[0], kind))


def frame(there, seen, head=None):
    """Where the figure stands in a picture: {ground, top, middle, high} in pixels. From the front and from
    behind the middle lies halfway between the finger tips; from the side it goes by the head."""
    core = pixels.grown(pixels.shrunk(there, 1), 1) & there  # without the dust
    y, x = np.nonzero(core if core.any() else there)
    if not len(y):
        raise ValueError("图里没有东西")
    ground, top = float(y.max() + 1), float(y.min())
    if seen not in ("front", "back") and head is not None and head.any():
        x = np.nonzero(head)[1]
    return {"ground": ground, "top": top, "middle": (x.min() + x.max() + 1) / 2, "high": ground - top}


def box(mask):
    """[left, top, right, bottom] of what is there, right and bottom just beyond it."""
    y, x = np.nonzero(mask)
    return [int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1]


def placed(where, at):
    """A box of the picture in the frame of the figure: [left, bottom, right, top]."""
    left, top, right, low = where
    m, g, h = at["middle"], at["ground"], at["high"]
    return [round(float(q), 5) for q in ((left - m) / h, (g - low) / h, (right - m) / h, (g - top) / h)]


def sides(name, layer, seen, middle):
    """{name: layer}, a pair apart into the character's left and right one. What hangs together across the
    middle stays one piece."""
    if name not in PAIRS:  # one side alone among them
        return {name: layer}
    if seen in ("left", "right"):  # the near one
        return {f"{name}_{'L' if seen == 'left' else 'R'}": layer}
    there = layer[..., 3] > 0.3
    number, many = pixels.labels(there)
    size = np.bincount(number.ravel(), minlength=many + 1)
    x = np.bincount(number.ravel(), np.tile(np.arange(there.shape[1]) + 0.5, there.shape[0]), many + 1)
    centre = x / np.maximum(size, 1)
    across = np.bincount(
        number.ravel(), (number > 0).ravel() & (np.indices(there.shape)[1].ravel() < middle), many + 1
    )
    share = across / np.maximum(size, 1)
    large = [k for k in range(1, many + 1) if size[k] >= SPECK * there.sum()]
    if any(0.1 < share[k] < 0.9 for k in large):
        return {name: layer}
    first = np.append(False, centre[1:] < middle)[number] & there
    if not first.any() or not (there & ~first).any():
        only = first.any()
        return {f"{name}_{'R' if only == (seen != 'back') else 'L'}": layer}
    rim = 2 + max(there.shape) // 400  # the soft rim goes along with its side, and nothing else does
    near = pixels.grown(first, rim)
    out = {}
    for side, own in ((True, near), (False, pixels.grown(there & ~first, rim) & ~near)):
        q = layer.copy()
        q[~own, 3] = 0
        out[f"{name}_{'R' if side == (seen != 'back') else 'L'}"] = q
    return dict(sorted(out.items()))


def normal(layer, at):
    """The part alone at the common size: (picture, its box in the frame)."""
    left, top, right, low = where = box(layer[..., 3] > 0.02)
    k = HIGH / at["high"]
    size = max(round((low - top) * k), 1), max(round((right - left) * k), 1)
    cut = layer[top:low, left:right]
    cut = np.pad(cut, ((1, 1), (1, 1), (0, 0)))  # so that even one row can be enlarged
    return stack.moved(cut, k, 0, 0, size), where, placed(where, at)


def close(layer):
    """The part alone, as large as a square of CLOSE pixels lets its outline be: (picture, the box of the
    layer the whole square covers, times larger). Scaled to that box it is back in its place."""
    left, top, right, low = box(layer[..., 3] > 0.02)
    k = CLOSE * (1 - 2 * RIM) / max(right - left, low - top)
    cut = np.pad(layer[top:low, left:right], ((1, 1), (1, 1), (0, 0)))
    half, x, y = CLOSE / k / 2, (left + right) / 2, (top + low) / 2
    square = [round(float(v), 3) for v in (x - half, y - half, x + half, y + half)]
    return stack.moved(cut, k, 0, 0, (CLOSE, CLOSE)), square, round(float(k), 3)


def board(pictures, cell=320, across=6):
    """Close-ups side by side on grey, which shows white parts and dark ones alike: (picture, the upper left
    corner of every cell)."""
    down = -(-len(pictures) // across)
    out = np.full((down * cell, min(across, len(pictures)) * cell, 3), 0.62)
    corners = []
    for i, q in enumerate(pictures):
        y, x = i // across * cell, i % across * cell
        k = cell / q.shape[0]
        q = np.dstack([q[..., :3] * q[..., 3:], q[..., 3]])
        q = np.dstack([shrunk(q[..., c], 1 / k) for c in range(4)])
        out[y : y + cell, x : x + cell] = q[..., :3] + out[y : y + cell, x : x + cell] * (1 - q[..., 3:])
        out[y, x : x + cell] = out[y : y + cell, x] = 0.45
        corners.append((y, x))
    return out, corners


def put_back(parts, shape):
    """The picture made again out of what the list says: [(normalised part, its box in the picture)], front
    first."""
    out = np.zeros((*shape, 4))
    for q, (left, top, right, low) in reversed(parts):
        tall, wide = low - top, right - left
        q = np.pad(q, ((1, 1), (1, 1), (0, 0)), "edge")
        q = stack.moved(q, tall / (q.shape[0] - 2), 0, 0, (tall, wide))
        a, under = q[..., 3:], out[top:low, left:right]
        whole = a + under[..., 3:] * (1 - a)
        rgb = (q[..., :3] * a + under[..., :3] * under[..., 3:] * (1 - a)) / np.maximum(whole, 1e-6)
        out[top:low, left:right] = np.dstack([rgb, whole])
    return out


def unlevel(places):
    """Parts that stand at another height in another view: [(part, view, view, how much of the height)].
    `places`: {view: {part: box in the frame}}."""
    said = []
    names = sorted({n for q in places.values() for n in q})
    for name in names:
        seen = [(v, q[name]) for v, q in places.items() if name in q]
        for (one, a), (two, b) in ((p, q) for i, p in enumerate(seen) for q in seen[i + 1 :]):
            off = max(abs(a[1] - b[1]), abs(a[3] - b[3]))
            if off > LEVEL:
                said.append((name, one, two, round(off, 3)))
    return said

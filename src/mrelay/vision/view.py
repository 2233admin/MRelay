# SPDX-License-Identifier: GPL-3.0-only
"""One camera for everything: from where a drawing or a render looks at the world, and how large. No bpy.

`turn` goes round the upright axis: 0 looks at the front (from -Y, X to the right), 90 from +X, 180 at the
back. `tilt` looks down from above. All rays are parallel, as in a design sheet."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import pixels, raster

NAMES = {"front": 0.0, "right": 90.0, "back": 180.0, "left": 270.0}


@dataclass(frozen=True)
class View:
    turn: float = 0.0
    tilt: float = 0.0
    scale: float = 100.0  # pixels for one unit
    x: float = 0.0  # where the origin of the world lies, in pixels from the left and the upper edge
    y: float = 0.0

    @property
    def axes(self):
        """(right, down, away) as rows: what a step in the world is in the picture."""
        t, k = np.radians([self.turn, self.tilt])
        right = np.array([np.cos(t), np.sin(t), 0.0])
        eye = np.array([np.sin(t) * np.cos(k), -np.cos(t) * np.cos(k), np.sin(k)])
        return np.stack([right, np.cross(right, eye), -eye])

    def project(self, points):
        """[x, y, how far away] of world points; the first two in pixels, the last in units."""
        p = np.asarray(points, float) @ self.axes.T
        return np.stack([p[..., 0] * self.scale + self.x, p[..., 1] * self.scale + self.y, p[..., 2]], -1)


def turn_of(name):
    """A view by its name or by its degrees."""
    try:
        return NAMES[name] if name in NAMES else float(name) % 360
    except (TypeError, ValueError):
        raise ValueError(f"视图写 {'、'.join(NAMES)}，或者转几度，0 是正面、90 是从 +X 看：{name}") from None


def shown(view, triangles, height, width):
    """(number of the triangle in front at every pixel or -1, how far away it is in units)."""
    corners = view.project(triangles)
    corners[..., :2] -= 0.5  # pixel n has its middle at n + 0.5
    return raster.frontmost(corners, height, width)


def outline(view, triangles, height, width):
    """Where one sees anything of the triangles."""
    return raster.covered(view.project(triangles)[..., :2] - 0.5, height, width)


def framed(triangles, turn=0.0, tilt=0.0, size=640, edge=0.06):
    """The view that shows everything, and the (height, width) of the picture: its longer side is `size`."""
    p = View(turn, tilt, 1.0).project(np.asarray(triangles).reshape(-1, 3))[:, :2]
    low, high = p.min(0), p.max(0)
    span = np.maximum(high - low, 1e-9)
    scale = size * (1 - 2 * edge) / span.max()
    wide, tall = np.maximum(np.ceil(span * scale + 2 * edge * size), 1).astype(int)
    middle = (low + high) / 2 * scale
    return View(turn, tilt, scale, wide / 2 - middle[0], tall / 2 - middle[1]), (tall, wide)


# ---------------------------------------------------------------- one shape over another
def overlap(a, b):
    """0..1: what both masks have in common, over what either has."""
    either = (a | b).sum()
    return float((a & b).sum() / either) if either else 1.0


def edge(mask):
    """The pixels of the mask that lie at its edge; the border of the picture is none."""
    m = np.pad(np.asarray(mask, bool), 1, mode="edge")
    return mask & ~(m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:])


def apart(want, have):
    """How far the outline of one shape lies from the other's, in pixels, both ways: the mean, what 95 of 100
    stay below, the most and where that is. `spots`: the worst places [x, y, pixels], + where `have` sticks
    out, - where it falls short."""
    if not want.any() or not have.any():
        raise ValueError("有一边是空的，没有轮廓可以比")
    off, near = [], 24
    for line, other, out in ((want, have, have), (have, want, ~want)):
        y, x = np.nonzero(edge(line))
        rest = ~edge(other)
        far = pixels.distance(rest, near)[y, x]  # to the outline itself, from either side
        if far.max() >= near:  # seldom, and measuring it all takes many times longer
            far = pixels.distance(rest)[y, x]
        off.append(np.stack([x + 0.5, y + 0.5, far, np.where(out[y, x], 1, -1)], 1))
    every = np.concatenate(off)
    every = every[np.argsort(-every[:, 2], kind="stable")]
    worst, spots, least = every[0], [], 0.08 * max(want.shape)
    for x, y, d, sign in every[every[:, 2] > 1][:4000]:
        if all(np.hypot(x - s[0], y - s[1]) > least for s in spots):
            spots.append([round(float(x), 1), round(float(y), 1), round(float(sign * d), 1)])
            if len(spots) == 6:
                break
    return {
        "mean": float(every[:, 2].mean()),
        "most_95": float(np.percentile(every[:, 2], 95)),
        "most": float(worst[2]),
        "at": [round(float(worst[0]), 1), round(float(worst[1]), 1)],
        "spots": spots,
    }


def _box(mask):
    y, x = np.nonzero(mask)
    return np.array([x.min(), y.min(), x.max() + 1, y.max() + 1], float)


def placed(mask, triangles, turn, tilt=0.0, small=160):
    """The view that lays the model over the shape in the picture as well as moving and scaling can, and the
    overlap. The boxes give the start; then every step that helps is kept, down to a quarter of a pixel.
    From one side a model always has the same outline, so it is drawn once and only that drawing is moved."""
    box = _box(mask)
    size = (box[2:] - box[:2]).max()
    shrink = max(size / small, 1.0)
    # work on a copy where the shape is `small` pixels large: the smallest step then is well below one of its
    # pixels
    tall, wide = (int(np.ceil(s / shrink)) + 8 for s in mask.shape)
    down, over = np.arange(tall) + 0.5, np.arange(wide) + 0.5
    rows = np.clip((down * shrink).astype(int), 0, mask.shape[0] - 1)
    cols = np.clip((over * shrink).astype(int), 0, mask.shape[1] - 1)
    want = mask[rows[:, None], cols]
    want[:, over * shrink >= mask.shape[1]] = False
    want[down * shrink >= mask.shape[0]] = False
    drawn, (height, width) = framed(triangles, turn, tilt, 2 * small, 0.02)
    shape = np.pad(outline(drawn, triangles, height, width), 1)  # whoever asks beyond it gets nothing
    have_box = _box(shape) - 1
    want_box = _box(want)
    grow = np.sqrt(np.prod(want_box[2:] - want_box[:2]) / np.prod(have_box[2:] - have_box[:2]))
    scale = float(drawn.scale * grow)
    centre = ((have_box[:2] + have_box[2:]) / 2 - [drawn.x, drawn.y]) / drawn.scale
    middle = (want_box[:2] + want_box[2:]) / 2 - centre * scale
    now = View(turn, tilt, scale, *middle)

    def score(v):
        k = drawn.scale / v.scale
        r = np.clip(np.floor((down - v.y) * k + drawn.y).astype(int) + 1, 0, height + 1)
        c = np.clip(np.floor((over - v.x) * k + drawn.x).astype(int) + 1, 0, width + 1)
        return overlap(want, shape[r[:, None], c])

    best, step = score(now), 4.0
    while step >= 0.25:
        for dx, dy, more in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
            k = now.scale * (1 + more * step / small)
            shift = centre * (now.scale - k)  # grows round its own middle
            one = replace(now, scale=k, x=now.x + dx * step + shift[0], y=now.y + dy * step + shift[1])
            if (got := score(one)) > best + 1e-6:
                now, best = one, got
                break
        else:
            step /= 2
    return View(turn, tilt, now.scale * shrink, now.x * shrink, now.y * shrink), best


def turned(mask, triangles, around=None, reach=180.0, tilt=0.0):
    """[(degrees, overlap)], the best first: from where the picture looks at the model. A silhouette is the
    same from straight behind, mirrored, so both come out when nothing else tells them apart."""
    begin = 0.0 if around is None else around
    known = {}

    def ask(t, small):
        t = round(t % 360, 2)
        if (t, small) not in known:
            known[t, small] = placed(mask, triangles, t, tilt, small)[1]
        return known[t, small]

    step = 15.0
    many = int(2 * reach // step)
    first = sorted({round((begin - reach + k * step) % 360, 2) for k in range(many + (reach < 180))})
    rough = sorted(first, key=lambda t: -ask(t, 64))
    tops = [t for i, t in enumerate(rough) if all(abs((t - u + 180) % 360 - 180) > step for u in rough[:i])][
        :3
    ]
    out = []
    for t in tops:
        s = step / 2
        while s >= 0.2:  # the smaller the step, the finer the picture it takes to tell
            fine = 128 if s > 1 else 384
            t = max((t - s, t, t + s), key=lambda u: ask(u, fine))
            s /= 2
        out.append((round(t % 360, 1), ask(t, fine)))
    return sorted(out, key=lambda o: -o[1])

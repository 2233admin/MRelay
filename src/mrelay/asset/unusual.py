# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Where a face is least like finished faces: the whole surface is compared, so a place nobody named is found.

A face is a grid of how far back the skin is, in distances from eye to chin: rows from the chin up, columns from
the middle out, `STEP` apart, nan where there is no skin (the openings of the eyes too). It tells broad shape only.
A thin ridge, like a lid carved as on a real person, does not stand out here and still has to be looked at."""

from __future__ import annotations

import numpy as np

STEP = 0.01
WIDE, HIGH = 90, 190
FEWEST = 8  # finished faces, below which "usual" means nothing
STEEP = 1.6  # the skin turns away from the front here: a small shift sideways reads as a large depth
# x from the middle, height above the chin; the eyes are at 1
PLACES = {
    "额头": (0, 0.6, 1.35, 1.75),
    "眉心鼻根": (0, 0.16, 0.98, 1.35),
    "眼睛上面": (0.2, 0.8, 1.06, 1.35),
    "眼睛下面": (0.2, 0.75, 0.66, 0.95),
    "鼻子": (0, 0.16, 0.5, 0.95),
    "嘴": (0, 0.3, 0.24, 0.5),
    "脸颊": (0.3, 0.75, 0.3, 0.66),
    "下巴": (0, 0.3, 0.04, 0.24),
}


def _broad(face, size=0.1):
    """The face without its fine relief, level with its own middle."""
    face = np.asarray(face, float)
    if face.shape != (HIGH, WIDE):
        raise ValueError(f"a face is a grid of {HIGH} by {WIDE}, not {face.shape}")
    slope = np.hypot(*np.gradient(face, STEP))
    ok = np.isfinite(slope) & (np.nan_to_num(slope, nan=np.inf) < STEEP)
    t = np.arange(-int(3 * size / STEP), int(3 * size / STEP) + 1) * STEP
    k = np.exp(-((t / size) ** 2) / 2)
    k /= k.sum()

    def blur(a):
        a = np.concatenate([a[:, 1:31][:, ::-1], a], 1)  # the other half
        for axis in (0, 1):
            a = np.apply_along_axis(
                lambda row: np.convolve(row, k, "full")[len(t) // 2 :][: len(row)], axis, a
            )
        return a[:, 30:]

    weight = blur(ok * 1.0)
    out = np.where(weight > 0.35, blur(np.where(ok, face, 0)) / np.maximum(weight, 1e-6), np.nan)
    return out - np.nanmedian(out[10:150, :70][ok[10:150, :70]])


def _score(face, others):
    z = np.full(face.shape, np.nan)
    seen = np.isfinite(others).sum(0) > len(others) / 2
    usual = np.nanmedian(others[:, seen], 0)
    spread = np.maximum(1.48 * np.nanmedian(abs(others[:, seen] - usual), 0), 0.01)
    z[seen] = np.clip((face[seen] - usual) / spread, -8, 8)
    out = {}
    for name, (a, b, c, d) in PLACES.items():
        part = z[round(c / STEP) : round(d / STEP), round(a / STEP) : round(b / STEP)]
        part = part[np.isfinite(part)]
        if len(part):
            out[name] = (float(np.sqrt(np.mean(part**2))), float(np.median(part)))
    return out


def unlike(face, finished, most=3):
    """[(place, times, "靠前" | "靠后")], the worst first. 1 is as far off as nine in ten finished faces reach when each
    is held against the rest; what is under 1 is usual and left out. What the drawing asks for may be unusual too."""
    if len(finished) < FEWEST:
        raise ValueError(f"at least {FEWEST} finished faces are needed, there are {len(finished)}")
    others = np.array([_broad(f) for f in finished])
    each = [_score(f, np.delete(others, i, 0)) for i, f in enumerate(others)]
    out = []
    for name, (size, way) in _score(_broad(face), others).items():
        usual = [e[name][0] for e in each if name in e]
        if len(usual) >= FEWEST and size > (limit := float(np.percentile(usual, 90))):
            out.append((name, size / max(limit, 1e-6), "靠后" if way > 0 else "靠前"))
    return sorted(out, key=lambda o: -o[1])[:most]

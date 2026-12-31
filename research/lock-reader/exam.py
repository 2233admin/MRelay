"""How good a reading of borders is. A border counts as found when a line of the reading lies within
`reach` pixels."""

import numpy as np
from scipy import ndimage


def thin(p, low=0.3):
    """The crests of a picture of lines, one pixel wide."""
    q = ndimage.gaussian_filter(p, 0.7)
    gy, gx = np.gradient(q)
    yy, yx = np.gradient(gy)
    _xy, xx = np.gradient(gx)
    a = 0.5 * np.arctan2(2 * yx, xx - yy)
    a = np.where(
        (xx + yy) / 2 + np.hypot((xx - yy) / 2, yx) > -((xx + yy) / 2 - np.hypot((xx - yy) / 2, yx)),
        a,
        a + np.pi / 2,
    )
    y, x = np.mgrid[: p.shape[0], : p.shape[1]].astype(float)
    side = [
        ndimage.map_coordinates(q, [y + s * np.sin(a), x + s * np.cos(a)], order=1, mode="nearest")
        for s in (1, -1)
    ]
    return (q >= side[0]) & (q >= side[1]) & (q > low)


def score(line, true, region=None, reach=2.0):
    """(share of the lines that are borders, share of the borders found, F)."""
    region = np.ones(line.shape, bool) if region is None else region
    to_true, to_line = (
        ndimage.distance_transform_edt(~m) if m.any() else np.full(m.shape, 99.0) for m in (true, line)
    )
    right = (to_true[line & region] <= reach).mean() if (line & region).any() else 0.0
    found = (to_line[true & region] <= reach).mean() if (true & region).any() else 0.0
    return right, found, 2 * right * found / max(right + found, 1e-9)


def best(p, true, region=None, reach=2.0, levels=tuple(k / 10 for k in range(1, 10))):
    """The best F over the threshold, which every rival is given as well."""
    rows = [(*score(thin(p, t), true, region, reach), t) for t in levels]
    return max(rows, key=lambda q: q[2])


def painted(lines, shape, k=1.0, at=(0, 0)):
    """Lines of points as pixels."""
    out = np.zeros(shape, bool)
    for q in lines:
        q = (np.asarray(q, float) - at) * k + (k - 1) / 2
        far = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
        s = np.arange(0, far[-1], 0.4)
        x, y = (np.interp(s, far, q[:, i]).round().astype(int) for i in (0, 1))
        on = (x >= 0) & (y >= 0) & (x < shape[1]) & (y < shape[0])
        out[y[on], x[on]] = True
    return out

"""Read a body off a drawn sheet by itself: front and side view of the figure in a plain suit, standing in an A pose.

The joints are found by the same rules as `anatomy.landmarks` finds them on a model, so that both mean the same place:
the ankle is where the leg is thinnest, the wrist the thinnest place behind the palm, the shoulder in line with the arm
above the armpit. What the drawing cannot tell is left out and said, never guessed. Pure NumPy.
"""

import numpy as np

from . import pose


def _runs(row, least=3):
    """[(first, after the last)] of the stretches that are true."""
    edge = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0]))
    return [(a, b) for a, b in edge.reshape(-1, 2) if b - a >= least]


def _figure(rgb, box):
    """(suit and skin, anything drawn) of one view. The suit is the commonest colour that is not the paper."""
    x0, y0, x1, y1 = (int(v) for v in box)
    part = rgb[y0:y1, x0:x1].astype(float)
    part = part / 255 if part.max() > 1.5 else part
    paper = np.median(np.vstack([part[:6].reshape(-1, 3), part[:, :4].reshape(-1, 3)]), 0)
    drawn = np.abs(part - paper).max(2) > 0.06
    keys = np.round(part[drawn] * 24).astype(int) @ [625, 25, 1]
    _, back, many = np.unique(keys, return_inverse=True, return_counts=True)
    suit = np.median(part[drawn][back == np.argmax(many)], 0)
    grey = part - part.mean(2, keepdims=True)
    same = np.abs(grey - (suit - suit.mean())).max(2) < 0.075  # lines and shades of the suit have its hue
    body = (same | (part[..., 0] - part[..., 2] > 0.02)) & drawn  # bare skin is warm, hair is neither
    return body, drawn


def _smooth(v, wide):
    k = np.exp(-(np.arange(-3 * wide, 3 * wide + 1) ** 2) / (2 * wide**2))
    v = np.asarray(v, float)
    return np.convolve(np.pad(v, 3 * wide, mode="edge"), k / k.sum(), "valid")


def _join(runs, gap=5):
    """Stretches with only a drawn line between them belong together."""
    out = []
    for a, b in runs:
        if out and a - out[-1][1] <= gap:
            out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def _curve(levels, values, wide=2):
    """A contour as a smooth line through what was seen; NaN is filled from its neighbours."""
    v = np.asarray(values, float)
    seen = np.isfinite(v)
    v = np.interp(levels, levels[seen], v[seen])
    near = np.lib.stride_tricks.sliding_window_view(np.pad(v, 3, mode="edge"), 7)
    return _smooth(np.median(near, 1), wide), seen


def let_down(rgb, front):
    """(picture, degrees): a figure drawn in a T with its arms let down to an A, so that it can be read like one; the
    degrees tell how the arms were drawn. One that stands in an A already comes back as it is."""
    drawn = _figure(rgb, front)[1]
    x0, y0 = int(front[0]), int(front[1])
    row, col = np.nonzero(drawn)
    middle = (col.min() + col.max()) / 2
    q = np.stack([col - middle, -row.astype(float)], 1)
    angle = pose.slant(q)
    if angle < 70:
        return rgb, angle
    shoulder, pit = pose.arm_line(q)
    parts = [(a, b) for a in (-0.33, 0, 0.33) for b in (-0.33, 0, 0.33)]
    out = np.array(rgb, float)
    paper = np.median(out[y0 : y0 + 8, x0 : int(front[2])].reshape(-1, out.shape[2]), axis=0)
    out[y0 + row, x0 + col] = paper
    full = np.zeros(out.shape[:2], bool)
    for a, b in parts:
        part = q + np.array([a, b])
        part = pose.swing(part, shoulder, pose.REST - angle, pose.flat_shares(part, shoulder, pit))
        at = (y0 - np.round(part[:, 1]).astype(int), x0 + np.round(part[:, 0] + middle).astype(int))
        ok = (at[0] >= 0) & (at[0] < out.shape[0]) & (at[1] >= 0) & (at[1] < out.shape[1])
        at = at[0][ok], at[1][ok]
        out[at] = np.asarray(rgb, float)[y0 + row[ok], x0 + col[ok]]
        full[at] = True
    for _ in range(3):  # where the skin was stretched, pixels are missing
        near = [np.roll(full, d, (0, 1)) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        colours = [np.roll(out, d, (0, 1)) for d in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        gap = ~full & (sum(near) > 2)
        out[gap] = (
            sum(c * n[..., None] for c, n in zip(colours, near, strict=True))
            / np.maximum(sum(near), 1)[..., None]
        )[gap]
        full |= gap
    return out.astype(np.asarray(rgb).dtype), angle


def read(rgb, front, side, crown, metres, fore=0.54):
    """The contours of a figure as curves over its height, and its joints, in metres.

    `front`, `side`: boxes [x0, y0, x1, y1] of the two views, in the side view the figure faces left. `crown`: the row
    of the top of the skull without hair, `metres`: how high that is. `fore`: how far down the arm the elbow is, as
    measured on the base."""
    suit, drawn = _figure(rgb, front)
    s_suit, s_drawn = _figure(rgb, side)
    ground = int(np.flatnonzero(drawn.any(1))[-1]) + 1
    s_ground = int(np.flatnonzero(s_drawn.any(1))[-1]) + 1
    tall = ground - (crown - front[1])
    unit = metres / tall
    up = lambda y: (ground - np.asarray(y, float)) * unit  # noqa: E731
    middle = float(
        np.median(
            [
                (r[0][0] + r[-1][1]) / 2
                for y in range(ground - int(0.4 * tall), ground)
                if len(r := _runs(drawn[y])) >= 2
            ]
        )
    )
    m = round(middle)
    crotch = next(
        y for y in range(ground - int(0.62 * tall), ground) if not suit[y : y + 4, m - 1 : m + 2].any()
    )

    # One arm, from the hip upwards while it stands clear of the trunk, and down to the finger tips.
    arm, body = {}, {}

    def follow(y, step, last):
        while True:
            runs = _join(_runs(suit[y]), 3)
            inner = next((r for r in runs if r[0] <= m < r[1]), None)
            if inner:
                body[y] = inner
            out = [r for r in runs if r[0] > (inner[1] if inner else m + 0.1 * tall) + 1]
            near = [r for r in out if min(r[1], last[1]) - max(r[0], last[0]) > 0]
            if not near:
                return y - step
            last = max(near, key=lambda r: r[1] - r[0])
            arm[y] = last
            y += step

    first, away = crotch - int(0.07 * tall), []
    while not away and first > ground - 0.85 * tall:  # short arms end higher
        away = [r for r in _runs(suit[first], 5) if r[0] > m + 0.1 * tall]
        first -= 0 if away else 2
    if not away:
        raise ValueError("正面图上手臂没有离开身体；要双臂张开的 A 或 T 站姿")
    clear = follow(first, -1, away[-1])
    tip_y = follow(first, 1, away[-1])
    for y in range(clear - int(0.12 * tall), crotch):
        run = next((r for r in _join(_runs(suit[y]), 3) if r[0] <= m < r[1]), None)
        if run:
            body[y] = run
    ys = np.arange(clear, tip_y + 1)
    left, right = np.array([arm[y] for y in ys], float).T
    centre = _smooth((left + right) / 2, 3)
    slope = _smooth(np.gradient(centre), 8)
    lean = 1 / np.hypot(1, slope)
    wide = _smooth((right - left) * lean, 2)
    tip = np.array([right[-1] - 1, tip_y])
    off = np.hypot(centre - tip[0], ys - tip[1])
    hand = 0.105 * tall  # people's hands are a ninth of their height, a drawn one somewhat less
    palm = np.flatnonzero((off > 0.35 * hand) & (off < 0.8 * hand))
    palm = palm[np.argmax(wide[palm])]
    zone = np.flatnonzero((np.arange(len(ys)) < palm) & (off < 1.5 * hand))
    w = zone[np.argmin(wide[zone])]
    outer = {}
    for y in range(clear - int(0.12 * tall), clear):
        ends = [q[1] for q in _runs(suit[y]) if q[0] < m + 0.16 * tall]
        if ends:
            outer[y] = max(ends)
    # On people the joint lies 0.71 of the way from the middle to the outside of the shoulder (0.68 to 0.77 on five
    # bodies), 0.034 of the height under the skin (0.023 to 0.046). The armpit does not serve, a chest hides it, nor does
    # the line of the arm: on a sloping shoulder it leads to the neck.
    rows = np.array(sorted(outer))
    edge = np.array(
        [np.median([outer[k] for k in rows if abs(k - y) <= 6]) for y in rows]
    )  # no strands of hair
    joint, x = clear, middle + 0.71 * (float(edge[-1]) - middle)
    for y, far in zip(rows[::-1], edge[::-1], strict=True):
        joint, x = int(y), middle + 0.71 * (far - middle)
        if y - rows[np.argmax(edge >= x)] <= 0.034 * tall:
            break
    shoulder = np.array([x, joint])
    wrist = np.array([centre[w], ys[w]])
    elbow = shoulder + (wrist - shoulder) * fore
    along = np.linalg.norm(np.stack([centre, ys], 1) - shoulder, axis=1)
    e, r = np.linalg.norm(elbow - shoulder), np.linalg.norm(wrist - elbow)
    part = np.where(along < e, along / e, 1 + (along - e) / r)
    use = part <= 2.0
    arms = np.stack([part[use], wide[use] / 2 * unit], 1)

    # Side view: the front and the back line. The hand lies inside, the hair is of another colour.
    levels = np.arange(clear - int(0.1 * tall), ground - 2)
    lines = []
    for y in levels - ground + s_ground:
        lines.append(max(_join(_runs(s_suit[y])), key=lambda r: r[1] - r[0], default=(np.nan, np.nan)))
    ahead, seen_a = _curve(levels, [v[0] for v in lines])
    behind, seen_b = _curve(levels, [v[1] for v in lines])

    # Trunk from the front, down to the crotch; then the leg on the right of the picture.
    ty = np.arange(clear + 2, crotch)
    trunk_wide, _ = _curve(ty, [(body[y][1] - body[y][0]) / 2 if y in body else np.nan for y in ty])
    ly = np.arange(crotch + 3, ground - 2)
    legs = []
    for y in ly:
        runs = [q for q in _join(_runs(suit[y])) if q[0] >= m - 3 and (q[0] + q[1]) / 2 < m + 0.2 * tall]
        legs.append(max(runs, key=lambda q: q[1] - q[0]) if runs else (np.nan, np.nan))
    inside, _ = _curve(ly, [v[0] for v in legs])
    outside, _ = _curve(ly, [v[1] for v in legs])
    at = lambda v, y: np.interp(y, levels, v)  # noqa: E731
    solid = np.sqrt((outside - inside) * (at(behind, ly) - at(ahead, ly)))
    high = up(ly) / metres
    zone = np.flatnonzero((high > 0.045) & (high < 0.125))
    ankle = zone[np.argmin(solid[zone])]
    leg = up(crotch) / metres
    calf = np.flatnonzero((high > 0.3 * leg) & (high < 0.52 * leg))
    calf = calf[np.argmax(solid[calf])]
    zone = np.flatnonzero((high > high[calf] + 0.06 * leg) & (high < 0.66 * leg))
    knee = zone[np.argmin(solid[zone])]
    if solid[knee] > 0.995 * solid[zone[-1]] or solid[knee] > 0.995 * solid[zone[0]]:  # no waist at the knee
        knee = int(np.argmin(np.abs(high - 0.59 * leg)))
    stand = float((at(ahead, ly[ankle]) + at(behind, ly[ankle])) / 2)
    deep = lambda y: float((at(ahead, y) + at(behind, y)) / 2 - stand) * unit  # noqa: E731
    hip = crotch - 0.055 * tall
    spot = lambda x, y, d: [float((x - middle) * unit), float(d), float(up(y))]  # noqa: E731
    # The neck: the narrowest place over the shoulders, and where it widens into them.
    necks = [
        (y, q)
        for y in range(ground - int(0.95 * tall), joint)
        if (q := next((q for q in _join(_runs(suit[y]), 3) if q[0] <= m < q[1]), None))
    ]
    top = min(outer, key=lambda y: abs(outer[y] - shoulder[0]))
    necks = [(y, 2 * min(m - q[0], q[1] - m)) for y, q in necks if top - 0.05 * tall < y < top + 0.01 * tall]
    thin = min(v for _, v in necks)
    # The bare hand can be told in the side view, so how far forward it hangs is known.
    x0, y0, x1, y1 = (int(v) for v in side)
    hue = rgb[y0:y1, x0:x1].astype(float) / (255 if rgb.max() > 1.5 else 1)
    warm = hue[..., 0] - hue[..., 2] > 0.045
    reach = [
        np.flatnonzero(warm[y - ground + s_ground]) for y in (int(ys[w]) + 6, int(0.6 * tip_y + 0.4 * ys[w]))
    ]
    held = [float(v.mean()) if len(v) > 6 else None for v in reach]
    foot = max(b - a for a, b in _runs(s_drawn[s_ground - max(3, int(0.012 * tall))]))
    return {
        "unit": unit,
        "joints": {
            "hip": spot((inside[0] + outside[0]) / 2, hip, deep(crotch + 0.03 * tall)),
            "knee": spot((inside[knee] + outside[knee]) / 2, ly[knee], deep(ly[knee])),
            "ankle": spot((inside[ankle] + outside[ankle]) / 2, ly[ankle], 0.0),
            "shoulder": spot(*shoulder, 0.0), "elbow": spot(*elbow, 0.0), "wrist": spot(*wrist, 0.0),
            "tip": spot(*tip, 0.0), 
        },
        "neck": float(thin / 2 * unit), "top": float(up(top)), "height": float(metres),
        "hand": [None if v is None else (v - stand) * unit for v in held], "crotch": float(up(crotch)), "clear": float(up(clear)), "foot": float(foot * unit),
        "trunk": np.stack([up(ty), trunk_wide * unit], 1),
        "leg": np.stack([up(ly), (inside - middle) * unit, (outside - middle) * unit], 1),
        "side": np.stack([up(levels), (ahead - stand) * unit, (behind - stand) * unit], 1),
        "arm": arms,
        "hidden": float(1 - (seen_a & seen_b).mean()),
        "pixels": {"middle": middle + front[0], "ground": ground + front[1], "stand": stand + side[0]},
    }  # fmt: skip

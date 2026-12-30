"""Where hair and drawing disagree: skin the drawing shows and the hair covers, and hair it draws where skin shows.

Only the face is compared, because there the edge of the hair is what one sees; flowers, ribbons and the background
belong to neither side and never count."""

import numpy as np

from ..vision import pixels

LEAST = 25  # pixels of the drawing: a smaller patch is the width of a line
INK = 0.45  # what is darker than this share of the hair is no hair but ink on it
PAPER = 0.96  # where all three colours are above this the paper shows


def colours(rgb, hair, skin):
    """The colours of (skin, hair) in the drawing. `hair` and `skin` are masks of where to look: most of each has to be
    right, not all, so take them from the front view, where the least of either is hidden."""
    if hair.sum() < 50 or skin.sum() < 50:
        raise ValueError("原图正面看不到头发或脸，检查 middle 和 frame")
    return apart(np.median(rgb[skin], 0), np.median(rgb[hair], 0))


def apart(skin, hair):
    """(skin, hair), or a ValueError where the two colours, the paper and the ink cannot be told from each other: every
    lock would be measured on nothing but outlines, and nobody would see it."""
    if skin.min() > PAPER:
        raise ValueError("取到的皮肤颜色是白纸，换一个点")
    if hair.min() > PAPER or np.linalg.norm(1 - hair) < 0.12:
        raise ValueError("取到的头发颜色是白纸，换一个点；头发本来就白的，先在原图里给它铺一层浅灰")
    if hair.max() < 0.16:
        raise ValueError("取到的头发颜色和墨线一样黑，换一个点；头发本来就黑的，先在原图里把它提亮，墨线不动")
    if np.linalg.norm(hair - skin) < 0.12:
        raise ValueError("原图里头发和皮肤颜色太近，分不出边界")
    return skin, hair


def span(rgb):
    """(the darkest, the lightest) of the three colours at every pixel; `min` and `max` along so short an axis take
    many times as long."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return np.minimum(np.minimum(r, g), b), np.maximum(np.maximum(r, g), b)


def kinds(rgb, two):
    """1 where a pixel of the drawing is hair, 2 where it is skin, 0 where it is neither (lines, eyes, paper)."""
    a, b = two
    way = b - a
    off, (low, high) = rgb - a, span(rgb)
    out = np.zeros(rgb.shape[:2], int)
    out[(off @ way > 0.5 * (way @ way)) & (high > INK * b.max())] = 1
    out[np.einsum("...i,...i", off, off) < 0.35**2 * (way @ way)] = 2
    out[low > PAPER] = 0
    return out


def drawing(rgb, two):
    """`kinds` without the small patches of hair: an iris can have its colour, hair is the large patches only."""
    drawn = kinds(rgb, two)
    number, count = pixels.labels(drawn == 1)
    small = np.bincount(number.ravel(), minlength=count + 1) < 0.03 * drawn.size
    small[0] = False
    drawn[small[number]] = 0
    return drawn


def agreement(drawn, model, weight=1.0):
    """How well the open face agrees, 0..1: the overlap of the two openings over both together."""
    either = (drawn > 0) & (model > 0) & ((drawn == 2) | (model == 2))
    weight = np.broadcast_to(weight, drawn.shape)
    return float(weight[either & (drawn == model)].sum() / max(weight[either].sum(), 1e-9))


def compare(drawn, model, lock):
    """What is wrong, largest first: [{"kind": "over" or "bare", "lock", "at": (row, column), "size", "wide", "tall"}],
    and the masks of both. `model`: 1 hair, 2 skin, 0 anything else; `lock`: the number of the lock at every pixel."""
    over = pixels.solid((model == 1) & (drawn == 2))
    bare = pixels.solid((model == 2) & (drawn == 1))
    rows, columns = np.nonzero(model == 1)
    out = []
    for kind, mask in (("over", over), ("bare", bare)):
        for r, c in pixels.parts(mask, LEAST):
            if kind == "over":
                names, count = np.unique(lock[r, c], return_counts=True)
                whose = names[count.argmax()]
            elif len(rows):
                near = np.argmin((rows - r.mean()) ** 2 + (columns - c.mean()) ** 2)
                whose = lock[rows[near], columns[near]]
            else:
                whose = 0
            middle = np.argmin((r - r.mean()) ** 2 + (c - c.mean()) ** 2)
            where = (int(r[middle]), int(c[middle]))
            size = {"size": len(r), "wide": int(np.ptp(c)) + 1, "tall": int(np.ptp(r)) + 1}
            out.append({"kind": kind, "lock": int(whose), "at": where} | size)
    return sorted(out, key=lambda p: -p["size"]), (over, bare)

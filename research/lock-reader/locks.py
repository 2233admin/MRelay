"""From what the reader saw to locks: every pixel of hair gets the number of its lock. A lock cut in two by
a strand that crosses it is one lock again, because both halves were given the same numbers."""

import numpy as np
from scipy import ndimage


def join(said, low=0.35, near=0.9, least=12, by_own=True):
    hair = said["hair"][..., 0] > 0.5
    line = said["border"][..., 0]
    label, many = ndimage.label(hair & (line < low))
    if not many:
        return np.full(hair.shape, -1)
    size = np.bincount(label.ravel(), minlength=many + 1)
    label[size[label] < least] = 0
    keep = np.unique(label)[1:]
    own = said["own"]
    if by_own and len(keep) > 1:
        middle = np.stack([ndimage.mean(own[..., k], label, keep) for k in range(own.shape[-1])], 1)
        weight = size[keep].astype(float)
        group = np.arange(len(keep))
        far = np.linalg.norm(middle[:, None] - middle[None], axis=2)
        np.fill_diagonal(far, np.inf)
        while len(far) and far.min() < near:  # the two that are most alike become one, until none are
            i, j = np.unravel_index(far.argmin(), far.shape)
            middle[i] = (middle[i] * weight[i] + middle[j] * weight[j]) / (weight[i] + weight[j])
            weight[i] += weight[j]
            group[group == j] = i
            far[i] = far[:, i] = np.linalg.norm(middle - middle[i], axis=1)
            far[j], far[:, j], far[i, i] = np.inf, np.inf, np.inf
            gone = np.unique(np.setdiff1d(np.arange(len(keep)), group))
            far[i, gone] = far[gone, i] = np.inf
        table = np.zeros(many + 1, int)
        table[keep] = group + 1
        label = table[label]
    # what lies on the lines goes to the lock beside it
    at = ndimage.distance_transform_edt(label == 0, return_distances=False, return_indices=True)
    return np.where(hair, label[tuple(at)] - 1, -1)


def cover(mine, true, least=30):
    """How well the true locks are met: for each its best overlap, weighted by its size."""
    ids, many = np.unique(true[true >= 0], return_counts=True)
    total = got = 0
    for i, n in zip(ids, many, strict=True):
        if n < least:
            continue
        on = true == i
        cand, hit = np.unique(mine[on], return_counts=True)
        best = max(
            (h / (n + (mine == c).sum() - h) for c, h in zip(cand, hit, strict=True) if c >= 0), default=0
        )
        total, got = total + n, got + n * best
    return got / max(total, 1)

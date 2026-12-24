"""The Agent's latest clean view capture, for the camera director's photo (``component/director_overlay.py``).

A clean View3D capture (``get_clean_view3d_as_image``, no Studio UI, overlays or gizmos) publishes its pixels here
with the view's perspective matrix, so the director's shutter shows what the Agent really saw instead of reading the
drawn viewport. Pure Python and numpy: no bpy. Publishing and reading may happen on different threads.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import threading
from time import monotonic

import numpy as np

Matrix = Sequence[Sequence[float]]
Point = Sequence[float]

# Longest edge kept: the photo is shown far smaller, so this keeps the copy cheap.
MAX_EDGE = 1600


@dataclass(frozen=True)
class Photo:
    """RGBA uint8 pixels, top row first; ``perspective`` maps world points to clip space (row-major 4x4) as the
    view stood when the picture was taken; ``at`` is ``time.monotonic()``."""

    pixels: np.ndarray
    perspective: tuple[tuple[float, ...], ...] | None
    at: float

    @property
    def size(self) -> tuple[int, int]:
        return int(self.pixels.shape[1]), int(self.pixels.shape[0])


def _shrink_axis(data: np.ndarray, target: int, axis: int) -> np.ndarray:
    """Area-average ``data`` (float64) along ``axis`` down to ``target`` cells: every cell is the mean of the source
    span it covers, read off the running sum (linear inside a source cell), so the cost stays linear."""
    count = data.shape[axis]
    scale = count / target
    total = np.cumsum(data, axis=axis)
    zero_shape = list(data.shape)
    zero_shape[axis] = 1
    total = np.concatenate([np.zeros(zero_shape, data.dtype), total], axis=axis)
    edges = np.arange(target + 1, dtype=np.float64) * scale
    index = np.minimum(np.floor(edges).astype(np.int64), count - 1)
    fraction = edges - index
    shape = [1] * data.ndim
    shape[axis] = target + 1
    at_edges = np.take(total, index, axis=axis) + fraction.reshape(shape) * np.take(data, index, axis=axis)
    upper = np.take(at_edges, np.arange(1, target + 1), axis=axis)
    lower = np.take(at_edges, np.arange(target), axis=axis)
    return (upper - lower) / scale


def area_resize(pixels: np.ndarray, width: int, height: int) -> np.ndarray:
    """Exact area (box) resampling of an (h, w, c) image to ``width`` x ``height``: every output pixel averages the
    source area it covers, so a large view shrinks without stair steps. Never enlarges past the source."""
    source_h, source_w = int(pixels.shape[0]), int(pixels.shape[1])
    width, height = max(1, min(int(width), source_w)), max(1, min(int(height), source_h))
    if (width, height) == (source_w, source_h):
        return pixels.copy()
    data = pixels.astype(np.float64)
    if height != source_h:
        data = _shrink_axis(data, height, 0)
    if width != source_w:
        data = _shrink_axis(data, width, 1)
    if np.issubdtype(pixels.dtype, np.integer):
        return np.clip(np.rint(data), 0, np.iinfo(pixels.dtype).max).astype(pixels.dtype)
    return data.astype(pixels.dtype)


def subject_crop(size: tuple[int, int], perspective: Matrix | None, points: Sequence[Point], *, pad: float = .12, least: float = .3,
                 aspects: tuple[float, float] = (.75, 1.78)) -> tuple[int, int, int, int]:
    """The pixel box (x0, y0, x1, y1; top row 0) around ``points`` (world xyz) as seen through ``perspective``,
    padded by ``pad`` of its size, at least ``least`` of the picture each way, its aspect within ``aspects``, inside
    the picture. The whole picture when no point is in front of the view."""
    width, height = size
    whole = (0, 0, width, height)
    if perspective is None or not points or width < 2 or height < 2:
        return whole
    matrix = np.asarray(perspective, dtype=np.float64).reshape(4, 4)
    homogeneous = np.concatenate([np.asarray(points, dtype=np.float64).reshape(-1, 3),
                                  np.ones((len(points), 1))], axis=1)
    clip = homogeneous @ matrix.T
    front = clip[:, 3] > 1e-6
    if not front.any():
        return whole
    ndc = clip[front, :2] / clip[front, 3:4]
    xs = (ndc[:, 0] * .5 + .5) * width
    ys = (1. - (ndc[:, 1] * .5 + .5)) * height
    x0, x1 = float(np.clip(xs.min(), 0, width)), float(np.clip(xs.max(), 0, width))
    y0, y1 = float(np.clip(ys.min(), 0, height)), float(np.clip(ys.max(), 0, height))
    if x1 - x0 < 1. or y1 - y0 < 1.:
        return whole
    cx, cy = (x0 + x1) * .5, (y0 + y1) * .5
    w = max((x1 - x0) * (1. + pad * 2), width * least)
    h = max((y1 - y0) * (1. + pad * 2), height * least)
    low, high = aspects
    if w / h < low:
        w = h * low
    elif w / h > high:
        h = w / high
    w, h = min(w, width), min(h, height)
    left = min(max(0., cx - w * .5), width - w)
    top = min(max(0., cy - h * .5), height - h)
    return int(round(left)), int(round(top)), int(round(left + w)), int(round(top + h))


class PhotoSlot:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._photo: Photo | None = None

    def publish(self, pixels: np.ndarray, perspective: Matrix | None = None, *, at: float | None = None) -> None:
        """Keep ``pixels`` (h, w, 3 or 4; uint8 or float 0–1, top row first) as the latest capture."""
        data = np.asarray(pixels)
        if data.ndim != 3 or data.shape[2] not in (3, 4) or data.shape[0] < 2 or data.shape[1] < 2:
            return
        if data.dtype != np.uint8:
            data = np.clip(np.rint(data.astype(np.float32) * 255.), 0, 255).astype(np.uint8)
        if data.shape[2] == 3:
            data = np.concatenate([data, np.full(data.shape[:2] + (1,), 255, np.uint8)], axis=2)
        longest = max(data.shape[0], data.shape[1])
        if longest > MAX_EDGE:
            scale = MAX_EDGE / longest
            data = area_resize(data, round(data.shape[1] * scale), round(data.shape[0] * scale))
        matrix = None
        if perspective is not None:
            matrix = tuple(tuple(float(value) for value in row) for row in perspective)
        photo = Photo(np.ascontiguousarray(data), matrix, monotonic() if at is None else float(at))
        with self._lock:
            self._photo = photo

    def latest(self, since: float) -> Photo | None:
        """The latest capture taken at or after ``since`` (monotonic), else None."""
        with self._lock:
            photo = self._photo
        return photo if photo is not None and photo.at >= since else None

    def forget(self) -> None:
        with self._lock:
            self._photo = None


PHOTOS = PhotoSlot()

__all__ = ["MAX_EDGE", "PHOTOS", "Photo", "PhotoSlot", "area_resize", "subject_crop"]

"""Image aspect ratios from file headers, read off the draw thread.

The masonry grid places every card from its aspect ratio. Waiting for decoded
thumbnails would reflow the grid once per arriving image; a header read is a
few hundred bytes, so the whole library is measured before most thumbnails land.
"""
from __future__ import annotations

from collections.abc import Iterable
import threading

from ..core.media_normalize import image_dimensions

# Header sizes survive browser instances for the session; a replaced file is
# corrected by its decoded thumbnail, which the grid still checks.
_KNOWN: dict[str, float | None] = {}
_KNOWN_LIMIT = 50_000


def known_ratio(path: str) -> float | None:
    return _KNOWN.get(path)


class ImageRatioProbe:
    """Reads queued image headers on one worker; results are taken in batches."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._queue: list[str] = []
        self._results: dict[str, float] = {}
        self._worker: threading.Thread | None = None
        self._closed = False

    def request(self, paths: Iterable[str]) -> dict[str, float]:
        """Queue unknown paths in order; return ratios already known."""
        known: dict[str, float] = {}
        queued: list[str] = []
        for path in paths:
            if path in _KNOWN:
                ratio = _KNOWN[path]
                if ratio is not None:
                    known[path] = ratio
            else:
                queued.append(path)
        with self._lock:
            self._closed = False
            waiting = set(self._queue)
            self._queue.extend(path for path in queued if path not in waiting)
            if self._queue and (self._worker is None or not self._worker.is_alive()):
                self._worker = threading.Thread(target=self._run, name="IHO-AssetRatioProbe", daemon=True)
                self._worker.start()
        return known

    def pending(self) -> bool:
        with self._lock:
            return bool(self._queue) or self._worker is not None and self._worker.is_alive()

    def take(self) -> dict[str, float]:
        with self._lock:
            results, self._results = self._results, {}
        return results

    def close(self) -> None:
        with self._lock:
            self._queue.clear()
            self._results.clear()
            self._closed = True

    def _run(self) -> None:
        while True:
            with self._lock:
                if not self._queue:
                    self._worker = None
                    return
                path = self._queue.pop(0)
            size = image_dimensions(path)
            ratio = size[0] / size[1] if size is not None and size[0] > 0 and size[1] > 0 else None
            if len(_KNOWN) >= _KNOWN_LIMIT:
                _KNOWN.clear()
            _KNOWN[path] = ratio
            if ratio is not None:
                with self._lock:
                    if not self._closed:
                        self._results[path] = ratio

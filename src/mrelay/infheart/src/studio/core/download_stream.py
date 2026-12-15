"""Streaming, progress and verification shared by file download workers."""
from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

CHUNK_SIZE = 64 * 1024


class DownloadCancelled(Exception):
    pass


class CorruptDownload(Exception):
    """The bytes cannot be reused in a resumed transfer."""


@dataclass(frozen=True)
class TransferProgress:
    received: int = 0
    total: int | None = None
    speed: float = 0.0

    @property
    def fraction(self) -> float | None:
        return self.received / self.total if self.total else None


@dataclass(frozen=True)
class ArchiveProgress:
    phase: Literal["waiting", "downloading", "verifying", "installing"]
    transfer: TransferProgress = TransferProgress()


ArchiveObserver = Callable[[ArchiveProgress], None]


def write_verified_stream(
    chunks: Iterable[bytes], part: Path, *, offset: int, total: int | None, checksum: str,
    cancel: threading.Event, report: Callable[[TransferProgress], None],
    clock: Callable[[], float] = time.monotonic,
) -> TransferProgress:
    """Append a confirmed range, or write a full body, and verify the completed file."""
    digest = hashlib.sha256()
    if offset:
        with part.open("rb") as existing:
            while block := existing.read(CHUNK_SIZE * 16):
                if cancel.is_set():
                    raise DownloadCancelled("Canceled")
                digest.update(block)

    received = offset
    progress = TransferProgress(received, total)
    report(progress)
    window_start = clock()
    window_bytes = 0
    with part.open("ab" if offset else "wb") as output:
        for chunk in chunks:
            if cancel.is_set():
                raise DownloadCancelled("Canceled")
            if not chunk:
                continue
            received += len(chunk)
            if total is not None and received > total:
                raise CorruptDownload(f"{part.name} is larger than expected")
            output.write(chunk)
            digest.update(chunk)
            window_bytes += len(chunk)
            now = clock()
            elapsed = now - window_start
            speed = progress.speed
            if elapsed >= 1.5:
                speed = window_bytes / elapsed
                window_start, window_bytes = now, 0
            progress = TransferProgress(received, total, speed)
            report(progress)

    if cancel.is_set():
        raise DownloadCancelled("Canceled")
    if total is not None and received != total:
        raise ConnectionError(f"{part.name} is incomplete ({received} of {total} bytes)")
    if digest.hexdigest() != checksum:
        raise CorruptDownload("The download failed its integrity check (SHA-256 checksum mismatch)")
    return TransferProgress(received, received, progress.speed)

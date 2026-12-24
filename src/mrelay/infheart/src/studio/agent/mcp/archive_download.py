"""Verified runtime archives with a persistent partial file and bounded downloads."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

from ......core.requests_gate import RequestException

from ...core.download_stream import (CHUNK_SIZE, ArchiveObserver, ArchiveProgress, CorruptDownload, DownloadCancelled,
                                     TransferProgress, write_verified_stream)
from ..file_lock import try_lock_file
from .http_session import HttpSession


_DOWNLOAD_SLOTS = threading.BoundedSemaphore(2)
_ATTEMPTS = 3
_RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
_SEGMENTS = 4

RangeSessionFactory = Callable[[], AbstractContextManager[HttpSession]]


class ArchiveDownloadError(RuntimeError):
    pass


@contextmanager
def archive_lock(path: Path, cancel: threading.Event) -> Iterator[None]:
    # The OS releases the lease if Blender exits. Keep the inode for other waiters.
    while not cancel.is_set():
        stream = try_lock_file(path)
        if stream is not None:
            with stream:
                yield
            return
        cancel.wait(0.1)
    raise DownloadCancelled("Canceled")


@contextmanager
def _download_slot(cancel: threading.Event) -> Iterator[None]:
    while not cancel.is_set():
        if _DOWNLOAD_SLOTS.acquire(timeout=0.1):
            try:
                if cancel.is_set():
                    break
                yield
                return
            finally:
                _DOWNLOAD_SLOTS.release()
    raise DownloadCancelled("Canceled")


def _matches_checksum(path: Path, checksum: str) -> bool:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == checksum


def _resume_info(path: Path) -> tuple[str, str, int | None]:
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        url, etag, size = info["url"], info["etag"], info["size"]
        if isinstance(url, str) and isinstance(etag, str) and (size is None or isinstance(size, int)):
            return url, etag, size
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return "", "", None


def _write_resume_info(path: Path, url: str, etag: str, size: int | None) -> None:
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps({"url": url, "etag": etag, "size": size}), encoding="utf-8")
    pending.replace(path)


def _content_range(response: HttpResponse) -> tuple[int, int, int] | None:
    match = _RANGE.fullmatch(response.headers.get("Content-Range", ""))
    return (int(match[1]), int(match[2]), int(match[3])) if match else None


def _retain_prefix(pieces: tuple[Path, ...], boundaries: tuple[int, ...]) -> int:
    # Segment zero is the ordinary partial. Every byte appended here must extend that prefix.
    part = pieces[0]
    received = part.stat().st_size if part.is_file() else 0
    if received != boundaries[1]:
        return received
    with part.open("ab") as output:
        for piece, start in zip(pieces[1:], boundaries[1:]):
            if received != start or not piece.is_file():
                break
            with piece.open("rb") as source:
                shutil.copyfileobj(source, output)
            received = output.tell()
    return received


def _receive_segmented(
    session: HttpSession, range_sessions: RangeSessionFactory, url: str, pieces: tuple[Path, ...],
    info: Path, checksum: str, cancel: threading.Event, report: ArchiveObserver,
    headers: Mapping[str, str], timeout: tuple[float, float],
) -> TransferProgress | None:
    identity_headers = {**headers, "Accept-Encoding": "identity"}
    try:
        response = session.get(url, headers={**identity_headers, "Range": "bytes=0-0"}, stream=True, timeout=timeout)
        try:
            bounds = _content_range(response)
            if (response.status_code != 206 or not bounds or bounds[:2] != (0, 0) or bounds[2] < _SEGMENTS
                    or response.headers.get("Content-Encoding", "identity").lower() != "identity"):
                return None
            total = bounds[2]
            endpoint = response.url or url
            etag = response.headers.get("ETag", "")
        finally:
            response.close()
    except RequestException:
        return None

    _write_resume_info(info, url, etag, total)
    boundaries = tuple(total * index // _SEGMENTS for index in range(_SEGMENTS + 1))
    received_by_piece = [0] * _SEGMENTS
    progress_lock = threading.Lock()
    stop = threading.Event()
    started = time.monotonic()

    def fetch(index: int) -> None:
        if cancel.is_set() or stop.is_set():
            return
        start, end = boundaries[index:index + 2]
        request_headers = {**identity_headers, "Range": f"bytes={start}-{end - 1}"}
        if etag.startswith('"'):
            request_headers["If-Range"] = etag
        with range_sessions() as worker:
            response = worker.get(endpoint, headers=request_headers, stream=True, timeout=timeout)
            try:
                if (response.status_code != 206 or _content_range(response) != (start, end - 1, total)
                        or response.headers.get("Content-Encoding", "identity").lower() != "identity"
                        or (etag and response.headers.get("ETag", etag) != etag)):
                    raise CorruptDownload("The server returned a different download range")
                received = 0
                with pieces[index].open("wb") as output:
                    for chunk in response.iter_content(CHUNK_SIZE):
                        if cancel.is_set() or stop.is_set():
                            return
                        if received + len(chunk) > end - start:
                            raise CorruptDownload("A download range is larger than expected")
                        output.write(chunk)
                        received += len(chunk)
                        with progress_lock:
                            received_by_piece[index] = received
                if received != end - start:
                    raise ConnectionError("A download range ended early")
            finally:
                response.close()

    report(ArchiveProgress("downloading", TransferProgress(0, total)))
    progress = TransferProgress(0, total)
    completed = False
    try:
        with ThreadPoolExecutor(max_workers=_SEGMENTS, thread_name_prefix="archive-range") as workers:
            try:
                pending = {workers.submit(fetch, index) for index in range(_SEGMENTS)}
                while pending and not cancel.is_set():
                    done, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                    for task in done:
                        task.result()
                    with progress_lock:
                        received = sum(received_by_piece)
                    if received != progress.received:
                        elapsed = time.monotonic() - started
                        progress = TransferProgress(received, total, received / elapsed if elapsed >= 0.5 else 0.0)
                        report(ArchiveProgress("downloading", progress))
                completed = not pending and not cancel.is_set()
            finally:
                stop.set()
    except (CorruptDownload, ConnectionError, RequestException):
        pass
    finally:
        try:
            if completed:
                report(ArchiveProgress("verifying", progress))
            received = _retain_prefix(pieces, boundaries)
        finally:
            for piece in pieces[1:]:
                piece.unlink(missing_ok=True)

    if cancel.is_set():
        raise DownloadCancelled("Canceled")
    if not completed or received != total:
        return None
    if not _matches_checksum(pieces[0], checksum):
        pieces[0].unlink()
        info.unlink(missing_ok=True)
        return None
    return progress


def _receive(session: HttpSession, url: str, part: Path, info: Path, checksum: str,
             cancel: threading.Event, report: ArchiveObserver,
             headers: Mapping[str, str], timeout: tuple[float, float]) -> TransferProgress:
    offset = part.stat().st_size if part.is_file() else 0
    previous_url, previous_etag, previous_size = _resume_info(info)
    if offset and offset == previous_size:
        report(ArchiveProgress("verifying", TransferProgress(offset, offset)))
        if _matches_checksum(part, checksum):
            return TransferProgress(offset, offset)
        part.unlink()
        offset = 0

    request_headers = {**headers, "Accept-Encoding": "identity"}
    if offset:
        request_headers["Range"] = f"bytes={offset}-"
        if previous_url == url and previous_etag.startswith('"'):
            request_headers["If-Range"] = previous_etag
    response = session.get(url, headers=request_headers, stream=True, timeout=timeout)
    try:
        status = response.status_code
        if status in {408, 429} or status >= 500:
            raise ConnectionError(f"HTTP {status}")
        if status == 416 and offset:
            raise CorruptDownload("The server rejected the saved download range")
        if status not in {200, 206}:
            raise ArchiveDownloadError(f"HTTP {status}")
        if response.headers.get("Content-Encoding", "identity").lower() != "identity":
            raise ArchiveDownloadError("The server encoded the archive transfer")

        length = response.headers.get("Content-Length", "")
        size = int(length) if length.isdecimal() else None
        etag = response.headers.get("ETag", "")
        if status == 206:
            bounds = _content_range(response)
            if not bounds:
                raise CorruptDownload("The server returned an invalid download range")
            start, end, whole = bounds
            if (start != offset or not start <= end == whole - 1
                    or (size is not None and size != whole - start)
                    or (previous_size is not None and offset and previous_size != whole)
                    or (offset and previous_url == url and previous_etag and etag and previous_etag != etag)):
                raise CorruptDownload("The server returned a different download range")
            size = whole
        else:
            # A full response can replace a partial, including after an If-Range miss.
            offset = 0
            part.unlink(missing_ok=True)

        _write_resume_info(info, url, etag, size)
        return write_verified_stream(
            response.iter_content(CHUNK_SIZE), part, offset=offset, total=size, checksum=checksum,
            cancel=cancel, report=lambda value: report(ArchiveProgress("downloading", value)),
        )
    finally:
        response.close()


def download_archive(
    session: HttpSession, url: str, filename: str, checksum: str, cache: Path, cancel: threading.Event,
    report: ArchiveObserver = lambda _state: None, *, headers: Mapping[str, str] | None = None,
    timeout: tuple[float, float] = (10.0, 20.0),
    range_sessions: RangeSessionFactory | None = None,
) -> Path:
    """Return a verified archive. A range session factory opts fresh downloads into four connections."""
    checksum = checksum.lower()
    if (not re.fullmatch(r"[0-9a-f]{64}", checksum) or not filename or Path(filename).name != filename
            or filename in {".", ".."}):
        raise ValueError("A filename and SHA-256 checksum are required for an archive download")
    directory = cache / checksum
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / filename
    part = archive.with_name(f".{filename}.part")
    info = archive.with_name(f".{filename}.json")
    report(ArchiveProgress("waiting"))
    with archive_lock(directory / ".lock", cancel):
        if range_sessions is not None:
            pieces = (part, *(part.with_name(f"{part.name}.{index}") for index in range(1, _SEGMENTS)))
            for piece in pieces[1:]:
                piece.unlink(missing_ok=True)
        if archive.is_file():
            size = archive.stat().st_size
            report(ArchiveProgress("verifying", TransferProgress(size, size)))
            if _matches_checksum(archive, checksum):
                return archive
            archive.unlink()
        for attempt in range(_ATTEMPTS):
            try:
                if attempt:
                    report(ArchiveProgress("waiting"))
                with _download_slot(cancel):
                    progress = None
                    if attempt == 0 and range_sessions is not None and not part.is_file():
                        progress = _receive_segmented(session, range_sessions, url, pieces, info, checksum, cancel,
                                                      report, headers or {}, timeout)
                    if progress is None:
                        progress = _receive(session, url, part, info, checksum, cancel, report, headers or {}, timeout)
                if cancel.is_set():
                    raise DownloadCancelled("Canceled")
                report(ArchiveProgress("verifying", progress))
                part.replace(archive)
                info.unlink(missing_ok=True)
                return archive
            except (CorruptDownload, RequestException, ConnectionError) as error:
                if isinstance(error, CorruptDownload):
                    part.unlink(missing_ok=True)
                    info.unlink(missing_ok=True)
                if attempt == _ATTEMPTS - 1:
                    raise ArchiveDownloadError(str(error)) from error
                if cancel.wait(0.25 * (attempt + 1)):
                    raise DownloadCancelled("Canceled") from error
    raise AssertionError("Archive retry loop ended without a result")

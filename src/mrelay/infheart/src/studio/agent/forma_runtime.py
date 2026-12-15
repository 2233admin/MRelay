"""Run the bundled native Forma CLI without giving a script host file access.

Each Forma process is single-threaded and small (a typical script runs in tens of
milliseconds), so drafts run in a shared pool sized from the host's cores and
memory. Jobs over the pool size wait in a queue that serves conversations in turn;
a job's timeout starts when its process starts, not while it waits.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from concurrent.futures import TimeoutError as _WaitTimeout
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from ...logger import logger
from ..assets.paths import app_cache_dir


FORMA_VERSION = "0.4.6"
MAX_SCRIPT_BYTES = 24 * 1024
MAX_PARTS = 48
METERS_PER_UNIT = {"m": 1.0, "cm": 0.01, "mm": 0.001, "um": 0.000001, "in": 0.0254, "ft": 0.3048}
_BUNDLE_ROOT = Path(__file__).resolve().parents[3] / "External" / "forma"
_MAX_MESH_BYTES = 24 * 1024 * 1024
_MAX_TRIANGLES = 150_000
_MAX_DIAGNOSTIC_BYTES = 512 * 1024
_MAX_PREVIEW_BYTES = 512 * 1024
_TIMEOUT_SECONDS = 20.0
_UNIT = re.compile(r"\bunit=(\w+)\b")
_DIAGNOSTIC = re.compile(r"^(?:query:|WARN|warn:)[^\n]*(?:\n[ \t]+[^\n]*)*", re.MULTILINE)
_INSTALL_LOCK = threading.Lock()
_Point = tuple[float, float, float]
# The pool: one process per logical core minus two for Blender, at most MAX_POOL_SIZE,
# and no more than a quarter of the memory at a heavy script's measured 400 MB each.
MIN_POOL_SIZE = 2
MAX_POOL_SIZE = 16
POOL_SIZE_ENV = "IHO_FORMA_WORKERS"
_MEMORY_PER_PROCESS = 400 << 20
_WAIT_POLL_SECONDS = 0.05
# Pool events for observers (a build placeholder's heartbeat): one per job transition.
EVENT_QUEUED = "queued"
EVENT_STARTED = "started"
EVENT_FINISHED = "finished"
EVENT_FAILED = "failed"
_CANCELLED = "The modeling task was cancelled or its Blender project changed."


class FormaError(RuntimeError):
    pass


@dataclass(frozen=True)
class FormaPart:
    name: str
    minimum: _Point
    maximum: _Point
    triangles: int


@dataclass(frozen=True)
class FormaEvaluation:
    unit: str
    parts: tuple[FormaPart, ...]
    diagnostics: tuple[str, ...]
    glb: Path
    preview: Path


@dataclass(frozen=True)
class _BundledBinary:
    path: Path
    sha256: str


_MACOS_ARM64 = _BundledBinary(
    _BUNDLE_ROOT / "forma-macos-arm64",
    "c3005dddcfdbd81061800d6eb858c2a1a92a7cd146629e37ff31176040ca63d4",
)
_WINDOWS_X64 = _BundledBinary(
    _BUNDLE_ROOT / "forma-windows-x64.exe",
    "36fb5d13b77f89878c7e3df29c1a5517c6fdc967faf9427d9d534ce500cebd32",
)


def _binary_for_host() -> _BundledBinary | None:
    architecture = platform.machine().lower()
    if sys.platform == "darwin" and architecture == "arm64":
        return _MACOS_ARM64
    if sys.platform == "win32" and architecture in {"amd64", "x86_64"}:
        return _WINDOWS_X64
    return None


def supported() -> bool:
    return _binary_for_host() is not None


def available() -> bool:
    bundle = _binary_for_host()
    return bundle is not None and bundle.path.is_file()


def _cached_binary_matches(path: Path, sha256: str) -> bool:
    if not path.is_file() or not os.access(path, os.X_OK):
        return False
    try:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == sha256
    except FileNotFoundError:
        return False


def _executable() -> Path:
    bundle = _binary_for_host()
    if bundle is None or not bundle.path.is_file():
        raise FormaError("The bundled Forma CLI is unavailable on this Blender host.")
    # Keep a verified executable in the private cache. Blender's ZIP installer
    # may omit the execute bit on macOS.
    with _INSTALL_LOCK:
        folder = app_cache_dir("forma") / FORMA_VERSION
        target = folder / f"forma{bundle.path.suffix}"
        if _cached_binary_matches(target, bundle.sha256):
            return target
        binary = bundle.path.read_bytes()
        if hashlib.sha256(binary).hexdigest() != bundle.sha256:
            raise FormaError("The bundled Forma CLI failed its checksum.")
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as stream:
            staged = Path(stream.name)
            try:
                stream.write(binary)
                stream.close()
                if sys.platform == "darwin":
                    staged.chmod(0o700)
                try:
                    staged.replace(target)
                except PermissionError:
                    # Another Blender instance may have installed and started
                    # the same executable before this process could replace it.
                    if not _cached_binary_matches(target, bundle.sha256):
                        raise
            finally:
                staged.unlink(missing_ok=True)
        return target


def _bounded_files(limits: tuple[tuple[Path, int], ...]) -> None:
    for path, limit in limits:
        try:
            size = path.stat().st_size
        except FileNotFoundError:
            continue
        if size > limit:
            raise FormaError(f"Forma exceeded the size limit for {path.name}. Simplify the model.")


def _point(values: list[float] | None) -> _Point:
    if (not isinstance(values, list) or len(values) != 3
            or any(isinstance(value, bool) or not isinstance(value, (int, float))
                   or not math.isfinite(value) for value in values)):
        raise FormaError("Forma returned invalid model bounds.")
    return float(values[0]), float(values[1]), float(values[2])


def _diagnostics(report_text: str) -> tuple[str, ...]:
    # Forma puts the detected planes and cylinders on indented lines below the
    # features query. Keep its details with the query within the output budget.
    entries: list[str] = []
    remaining = 6_400
    for match in _DIAGNOSTIC.finditer(report_text):
        entry = match[0][:min(remaining, 2_400)]
        entries.append(entry)
        remaining -= len(entry)
        if not remaining or len(entries) == 16:
            break
    return tuple(entries)


def _observation(output: Path, glb: Path, preview: Path) -> FormaEvaluation:
    try:
        report = json.loads(output.read_bytes())
    except (ValueError, UnicodeError) as exc:
        raise FormaError("Forma returned unreadable geometry diagnostics.") from exc
    if not isinstance(report, dict) or report.get("ok") is not True:
        raise FormaError("Forma did not confirm a valid model.")
    entries = report.get("parts")
    if not isinstance(entries, dict) or not 1 <= len(entries) <= MAX_PARTS:
        raise FormaError(f"The model must contain between 1 and {MAX_PARTS} named mesh parts.")
    parts: list[FormaPart] = []
    for name, part in entries.items():
        if not isinstance(part, dict) or part.get("watertight") is not True:
            raise FormaError(f"Forma did not confirm a closed mesh for {name}.")
        triangles = part.get("tris")
        if type(triangles) is not int or triangles <= 0:
            raise FormaError(f"Forma returned invalid geometry for {name}.")
        parts.append(FormaPart(name, _point(part.get("bbox_min")), _point(part.get("bbox_max")), triangles))
    if sum(part.triangles for part in parts) > _MAX_TRIANGLES:
        raise FormaError("The model has too many triangles to import. Reduce subdivisions or split it into models.")
    report_text = str(report.get("text", ""))
    match = _UNIT.search(report_text.partition("\n")[0])
    unit = match[1] if match else "m"
    if unit not in METERS_PER_UNIT:
        raise FormaError("Forma returned an unsupported model unit.")
    try:
        with glb.open("rb") as stream:
            mesh_header = stream.read(12)
            chunk_size = int.from_bytes(stream.read(4), "little")
            if stream.read(4) != b"JSON" or chunk_size > _MAX_DIAGNOSTIC_BYTES:
                raise FormaError("Forma returned an invalid scene manifest.")
            manifest = json.loads(stream.read(chunk_size))
        with preview.open("rb") as stream:
            png_header = stream.read(8)
    except FileNotFoundError as exc:
        raise FormaError("Forma did not produce the model and its preview.") from exc
    except (ValueError, UnicodeError) as exc:
        raise FormaError("Forma returned an unreadable scene manifest.") from exc
    if (mesh_header[:8] != b"glTF\x02\x00\x00\x00"
            or int.from_bytes(mesh_header[8:12], "little") != glb.stat().st_size
            or png_header != b"\x89PNG\r\n\x1a\n"):
        raise FormaError("Forma returned an invalid model or preview file.")
    nodes = manifest.get("nodes") if isinstance(manifest, dict) else None
    if not isinstance(nodes, list) or any(not isinstance(node, dict) for node in nodes):
        raise FormaError("Forma returned invalid scene nodes.")
    exported = [node.get("name") for node in nodes if "mesh" in node]
    if len(exported) != len(parts) or set(exported) != {part.name for part in parts}:
        raise FormaError("Export each mesh as its own named Forma-Pipe assignment. Use named assignments for copies.")
    return FormaEvaluation(unit, tuple(parts), _diagnostics(report_text), glb, preview)


def physical_memory() -> int:
    """Installed physical memory in bytes, or 0 when the host does not report it."""
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        # Windows has no sysconf; GlobalMemoryStatusEx reports it. Imported here: the utils package loads Blender,
        # which the Forma runtime and its tests do not need otherwise.
        from ...utils.memory_info import get_total_system_memory
        return int(get_total_system_memory() or 0)


def pool_size(cpu: int | None = None, memory: int | None = None) -> int:
    """How many Forma processes may run at once on this host.

    ``IHO_FORMA_WORKERS`` (1–32) overrides the computed size for tests and benchmarks.
    """
    override = os.environ.get(POOL_SIZE_ENV, "").strip()
    if override.isdigit() and 1 <= int(override) <= 32:
        return int(override)
    cores = (os.cpu_count() or 4) if cpu is None else cpu
    installed = physical_memory() if memory is None else memory
    by_memory = installed // 4 // _MEMORY_PER_PROCESS if installed > 0 else MAX_POOL_SIZE
    return max(MIN_POOL_SIZE, min(MAX_POOL_SIZE, cores - 2, by_memory))


@dataclass(eq=False)
class FormaJob:
    """One script waiting for or running in a pool process."""

    owner: str
    label: str
    source: bytes
    folder: Path
    cancel: threading.Event
    valid: Callable[[], bool]
    timeout: float
    id: str = field(default_factory=lambda: uuid4().hex)
    future: Future = field(default_factory=Future)
    state: str = "queued"
    queued_at: float = field(default_factory=time.monotonic)
    started_at: float = 0.0
    pool: FormaPool | None = None

    def result(self) -> FormaEvaluation:
        """Wait for the evaluation; a cancelled or stale job leaves the queue at once."""
        while True:
            try:
                return self.future.result(timeout=_WAIT_POLL_SECONDS)
            except _WaitTimeout:
                if self.state == "queued" and (self.cancel.is_set() or not self.valid()) and self.pool is not None:
                    self.pool.withdraw(self)

    def done(self) -> bool:
        return self.future.done()


PoolListener = Callable[[str, FormaJob], None]


class FormaPool:
    """Run Forma jobs in at most ``size`` processes; queued owners take turns.

    ``runner`` evaluates one job on a worker thread (tests inject a fake one).
    """

    def __init__(self, size: int, runner: Callable[[FormaJob], FormaEvaluation] | None = None) -> None:
        self.size = max(1, size)
        self._runner = runner or _run_job
        self._lock = threading.Lock()
        self._queues: dict[str, deque[FormaJob]] = {}
        self._turns: deque[str] = deque()
        self._running: set[FormaJob] = set()
        self._listeners: list[PoolListener] = []
        self._closed = False

    def submit(
        self,
        source: bytes,
        folder: Path,
        *,
        owner: str,
        cancel: threading.Event,
        valid: Callable[[], bool],
        timeout: float = _TIMEOUT_SECONDS,
        label: str = "",
    ) -> FormaJob:
        job = FormaJob(owner, label, source, folder, cancel, valid, min(timeout, _TIMEOUT_SECONDS), pool=self)
        with self._lock:
            if self._closed:
                raise FormaError("Forma is shutting down with Blender.")
            queue = self._queues.get(owner)
            if queue is None:
                # An owner with nothing waiting has not had a turn yet: it goes first.
                queue = self._queues[owner] = deque()
                self._turns.appendleft(owner)
            queue.append(job)
        self._emit(EVENT_QUEUED, job)
        self._pump()
        return job

    def running(self) -> int:
        with self._lock:
            return len(self._running)

    def queued(self, owner: str | None = None) -> int:
        with self._lock:
            if owner is not None:
                return len(self._queues.get(owner, ()))
            return sum(len(queue) for queue in self._queues.values())

    def on_event(self, listener: PoolListener) -> Callable[[], None]:
        """Call ``listener(event, job)`` on every job transition; returns the unsubscribe call."""
        with self._lock:
            self._listeners.append(listener)

        def unsubscribe() -> None:
            with self._lock:
                if listener in self._listeners:
                    self._listeners.remove(listener)

        return unsubscribe

    def withdraw(self, job: FormaJob) -> bool:
        """Take a job that has not started out of the queue; it fails as cancelled."""
        with self._lock:
            queue = self._queues.get(job.owner)
            if job.state != "queued" or queue is None or job not in queue:
                return False
            queue.remove(job)
            if not queue:
                del self._queues[job.owner]
                self._turns.remove(job.owner)
            job.state = "done"
        job.future.set_exception(FormaError(_CANCELLED))
        self._emit(EVENT_FAILED, job)
        return True

    def shutdown(self) -> None:
        """Refuse new jobs and cancel the waiting ones; running processes see their cancel events."""
        with self._lock:
            self._closed = True
            waiting = [job for queue in self._queues.values() for job in queue]
        for job in waiting:
            self.withdraw(job)

    def _next(self) -> FormaJob | None:
        # Called with the lock held: the owner at the front of the turn order runs one job,
        # then goes to the back if it has more.
        while self._turns:
            owner = self._turns.popleft()
            queue = self._queues.get(owner)
            if not queue:
                self._queues.pop(owner, None)
                continue
            job = queue.popleft()
            if queue:
                self._turns.append(owner)
            else:
                del self._queues[owner]
            return job
        return None

    def _pump(self) -> None:
        started: list[FormaJob] = []
        with self._lock:
            while len(self._running) < self.size:
                job = self._next()
                if job is None:
                    break
                job.state = "running"
                job.started_at = time.monotonic()
                self._running.add(job)
                started.append(job)
        for job in started:
            self._emit(EVENT_STARTED, job)
            threading.Thread(target=self._work, args=(job,), name="forma-job", daemon=True).start()

    def _work(self, job: FormaJob) -> None:
        try:
            evaluation = self._runner(job)
        except BaseException as exc:  # A worker thread reports every failure to its waiter.
            error = exc if isinstance(exc, FormaError) else FormaError(f"Forma failed: {exc}")
            if not isinstance(exc, FormaError):
                logger.exception("Forma job failed unexpectedly")
            with self._lock:
                self._running.discard(job)
                job.state = "done"
            job.future.set_exception(error)
            self._emit(EVENT_FAILED, job)
        else:
            with self._lock:
                self._running.discard(job)
                job.state = "done"
            job.future.set_result(evaluation)
            self._emit(EVENT_FINISHED, job)
        self._pump()

    def _emit(self, event: str, job: FormaJob) -> None:
        with self._lock:
            listeners = tuple(self._listeners)
        for listener in listeners:
            try:
                listener(event, job)
            except Exception:
                logger.exception("Forma pool listener failed")


_POOL_LOCK = threading.Lock()
_POOL: FormaPool | None = None


def pool() -> FormaPool:
    """The process-wide pool, sized for this host on first use."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is None or _POOL._closed:
            _POOL = FormaPool(pool_size())
        return _POOL


def shutdown_pool() -> None:
    global _POOL
    with _POOL_LOCK:
        current, _POOL = _POOL, None
    if current is not None:
        current.shutdown()


def _source(script: str) -> bytes:
    source = script.encode("utf-8")
    if not script.strip() or len(source) > MAX_SCRIPT_BYTES:
        raise FormaError(f"Provide a Forma-Pipe script of 1–{MAX_SCRIPT_BYTES} UTF-8 bytes.")
    return source


def submit(
    script: str,
    folder: Path,
    cancel: threading.Event,
    valid: Callable[[], bool],
    *,
    owner: str = "",
    label: str = "",
    timeout: float = _TIMEOUT_SECONDS,
) -> FormaJob:
    """Queue a script for evaluation in ``folder``, a fresh task directory owned by the caller."""
    return pool().submit(_source(script), folder, owner=owner, cancel=cancel, valid=valid, timeout=timeout,
                         label=label)


def evaluate(
    script: str,
    folder: Path,
    cancel: threading.Event,
    valid: Callable[[], bool],
    *,
    timeout: float = _TIMEOUT_SECONDS,
    owner: str = "",
) -> FormaEvaluation:
    """Evaluate a script in a fresh task directory owned by the caller."""
    return submit(script, folder, cancel, valid, owner=owner, timeout=timeout).result()


def _run_job(job: FormaJob) -> FormaEvaluation:
    """Worker thread: run one Forma process; its timeout starts now."""
    cancel, valid, folder = job.cancel, job.valid, job.folder
    try:
        if cancel.is_set() or not valid():
            raise FormaError(_CANCELLED)
        executable = _executable()
        script_path = folder / "model.forma"
        script_path.write_bytes(job.source)
        glb, preview, output, errors = (folder / name for name in ("model.glb", "preview.png", "result.json", "error.txt"))
        limits = ((glb, _MAX_MESH_BYTES), (preview, _MAX_PREVIEW_BYTES),
                  (output, _MAX_DIAGNOSTIC_BYTES), (errors, _MAX_DIAGNOSTIC_BYTES))
        deadline = time.monotonic() + job.timeout
        argv = [str(executable), "eval", "--strict", "--no-fs", "--json", "--scene",
                "--out", glb.name, "--render", preview.name, "--view", "iso", "--size", "384", "-"]
        child_env: dict[str, str] = {}
        creation_flags = 0
        if sys.platform == "win32":
            creation_flags = subprocess.CREATE_NO_WINDOW
            # Windows may need its system directory for side-by-side assemblies.
            system_root = os.environ.get("SystemRoot")
            if system_root:
                child_env["SystemRoot"] = system_root
        with (script_path.open("rb") as stdin, output.open("wb") as stdout, errors.open("wb") as stderr,
              subprocess.Popen(argv, stdin=stdin, stdout=stdout, stderr=stderr, cwd=folder,
                               env=child_env, creationflags=creation_flags) as process):
            try:
                while process.poll() is None:
                    if cancel.is_set() or not valid():
                        raise FormaError(_CANCELLED)
                    if time.monotonic() >= deadline:
                        raise FormaError("Forma timed out. Reduce the size or complexity of the model.")
                    _bounded_files(limits)
                    cancel.wait(0.05)
            finally:
                if process.poll() is None:
                    process.kill()
        if cancel.is_set() or not valid():
            raise FormaError(_CANCELLED)
        _bounded_files(limits)
        if process.returncode != 0:
            detail = errors.read_text(encoding="utf-8", errors="replace").strip()
            if not detail:
                detail = output.read_text(encoding="utf-8", errors="replace").strip()
                try:
                    failure = json.loads(detail)
                except ValueError:
                    failure = None
                if isinstance(failure, dict) and isinstance(failure.get("error"), str):
                    detail = failure["error"]
            raise FormaError(detail[:1800] or f"Forma failed with exit code {process.returncode}.")
        return _observation(output, glb, preview)
    except OSError as exc:
        raise FormaError(f"Forma could not run or save its draft: {exc.strerror or exc}") from exc

"""Background Blender processes that build what the Agent models with Python, while the user keeps working.

(W08) The worker pool, its protocol and the build tool live here and in ``tools/background_build_tools.py``.
Nothing here imports bpy: the add-on tells this module which Blender binary runs the workers (``set_binary``)
on the main thread when it registers.

Each worker is one low-priority background Blender (``background_blender_worker.py``) that reads one JSON
task per stdin line. Up to ``size`` run at once (D8: 2 normally, 4 on a host with 16 or more cores and 32 GB
or more of memory); jobs over that size wait in a queue that serves conversations in turn. A job that times
out kills its process, and the next job starts a fresh one.

心跳: a running worker says HEARTBEAT every 2 s. Ten silent seconds read slow; after 30 the pool reads the
process's CPU time, and a process whose CPU did not move is killed and the job runs again once in a fresh one
(reason "stalled" when that one hangs too). Each running job is a ``build`` lane of ``visibility.heartbeat``.
"""

from __future__ import annotations

import ctypes
import json
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import nullcontext
from concurrent.futures import TimeoutError as _WaitTimeout
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from ...logger import logger
from . import forma_runtime
from .visibility.heartbeat import BUILD as HEARTBEAT_BUILD, HEARTBEAT, SKIP, STALLED

PROTOCOL = "IHO-BUILD "
WORKER_SCRIPT = Path(__file__).with_name("background_blender_worker.py")
BUILD_COLLECTION = "Build"
DEFAULT_TIMEOUT_SECONDS = 120.0
MAX_TIMEOUT_SECONDS = 600.0
# D8: the two resident Blender processes become four on a large host.
POOL_SIZE = 2
LARGE_POOL_SIZE = 4
POOL_SIZE_ENV = "IHO_BLENDER_WORKERS"
_LARGE_CORES = 16
_LARGE_MEMORY = 32 * 1024 ** 3
START_SECONDS = 60.0
_WAIT_POLL_SECONDS = 0.05
_TAIL_LINES = 40
_CANCELLED = "The background build was cancelled."
_REASONS = frozenset({"cancelled", "timeout", "crashed", "failed", "not_started", "stalled"})
# 心跳 (seconds without a word from a running worker): slow, then stalled when its CPU time did not move.
SLOW_SECONDS = 10.0
STALL_SECONDS = 30.0
# Less CPU time than this between two reads is "not moving".
_CPU_MOVED_SECONDS = 0.2
# A stalled job runs again this many times in a fresh process.
STALL_RESTARTS = 1
# Heartbeat notes (msgids of i18n/translations/heartbeat.py).
_RESTART_NOTE = "Background Blender stopped answering; restarted it"
_BUSY_NOTE = "Background Blender is busy in a long step"

_LOCK = threading.Lock()
_BINARY = ""


def set_binary(path: str) -> None:
    """The Blender executable the workers run (``bpy.app.binary_path``); "" turns background builds off."""
    global _BINARY
    with _LOCK:
        _BINARY = str(path or "")


def binary() -> str:
    with _LOCK:
        return _BINARY


def available() -> bool:
    """Whether background Blender builds can run on this host."""
    path = binary()
    return bool(path) and Path(path).is_file()


def blender_command(binary_path: str | None = None) -> list[str]:
    """The worker's command line: factory-clean, autoexec off, two render threads, low priority set on spawn."""
    return [binary_path or binary(), "--background", "--factory-startup", "--disable-autoexec", "--threads", "2",
            "--python-exit-code", "1", "--python", str(WORKER_SCRIPT)]


def pool_size(cpu: int | None = None, memory: int | None = None) -> int:
    """How many background Blender processes may run at once on this host (D8).

    ``IHO_BLENDER_WORKERS`` (1–8) overrides the computed size for tests and benchmarks.
    """
    override = os.environ.get(POOL_SIZE_ENV, "").strip()
    if override.isdigit() and 1 <= int(override) <= 8:
        return int(override)
    cores = (os.cpu_count() or 4) if cpu is None else cpu
    installed = forma_runtime.physical_memory() if memory is None else memory
    return LARGE_POOL_SIZE if cores >= _LARGE_CORES and installed >= _LARGE_MEMORY else POOL_SIZE


class BuildError(RuntimeError):
    """A background build that produced no ``result.blend``; ``reason`` says why for the placeholder."""

    def __init__(self, message: str, reason: str = "failed", *, log: str = "", stopped: bool = False) -> None:
        super().__init__(message)
        self.reason = reason if reason in _REASONS else "failed"
        self.log = log
        self.stopped = stopped


@dataclass(frozen=True)
class BuildResult:
    """One landed-on-disk build: what ``result.blend`` holds and how big it stands in metres."""

    path: Path
    objects: int
    names: tuple[str, ...]
    bounds_m: list[list[float]] | None
    unit_m: float
    seconds: float
    log: str = ""
    warnings: tuple[str, ...] = ()


@dataclass(eq=False)
class BuildJob:
    """One build script waiting for or running in a worker."""

    owner: str
    label: str
    script: str
    folder: Path
    stop: threading.Event
    timeout: float
    expected: int | None
    on_progress: Callable[[int, int, str], None] | None
    pool: BlenderWorkerPool
    id: str = field(default_factory=lambda: uuid4().hex)
    future: Future = field(default_factory=Future)
    state: str = "queued"
    queued_at: float = field(default_factory=time.monotonic)
    started_at: float = 0.0
    # The conversation whose tracker shows this build (its root), and the hero running it.
    heartbeat_root: str = ""
    heartbeat_actor: str = ""
    restarts: int = 0

    @property
    def heartbeat_lane(self) -> str:
        return "build:" + self.id

    @property
    def path(self) -> Path:
        return self.folder / "result.blend"

    def result(self) -> BuildResult:
        """Wait for the build; a cancelled or stale job leaves the queue at once."""
        while True:
            try:
                return self.future.result(timeout=_WAIT_POLL_SECONDS)
            except _WaitTimeout:
                if self.state == "queued" and self.stop.is_set():
                    self.pool.withdraw(self)

    def done(self) -> bool:
        return self.future.done()

    def cancel(self) -> None:
        self.stop.set()
        if self.state == "queued":
            self.pool.withdraw(self)


@dataclass(eq=False)
class _Lane:
    """One worker process and the lines it still has to say."""

    process: subprocess.Popen
    lines: queue.SimpleQueue
    tail: deque[str]
    busy: bool = False


class BlenderWorkerPool:
    """Run build jobs in at most ``size`` resident background Blender processes; queued owners take turns.

    ``command`` replaces the worker command line (tests run a stand-in script with the same protocol).
    """

    def __init__(self, size: int, command: list[str] | None = None, *, start_seconds: float = START_SECONDS,
                 slow_seconds: float = SLOW_SECONDS, stall_seconds: float = STALL_SECONDS,
                 cpu_seconds: Callable[[subprocess.Popen], float | None] | None = None) -> None:
        self.size = max(1, int(size))
        self._slow_seconds = slow_seconds
        self._stall_seconds = max(stall_seconds, slow_seconds)
        # Reads a worker's CPU time (tests pass a fake process's).
        self._cpu_seconds = cpu_seconds or process_cpu_seconds
        self._command = list(command) if command else blender_command()
        # A caller-supplied command (tests) is run as is; the default command needs Blender's binary.
        self._needs_binary = command is None
        self._start_seconds = start_seconds
        self._lock = threading.Lock()
        self._queues: dict[str, deque[BuildJob]] = {}
        self._turns: deque[str] = deque()
        self._running: set[BuildJob] = set()
        self._lanes: list[_Lane] = []
        self._closed = False
        self._disabled = ""

    @property
    def closed(self) -> bool:
        return self._closed

    def submit(
        self,
        script: str,
        folder: Path,
        *,
        owner: str,
        stop: threading.Event | None = None,
        label: str = "",
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        expected: int | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
        heartbeat_root: str = "",
        heartbeat_actor: str = "",
    ) -> BuildJob:
        """Queue one build script; its ``result.blend`` goes into ``folder``. Raises :class:`BuildError`.

        ``heartbeat_root`` (the conversation whose tracker shows it) makes the running job a heartbeat lane.
        """
        if self._disabled:
            raise BuildError(f"Background Blender builds are unavailable: {self._disabled}", "not_started")
        if self._needs_binary and not available():
            raise BuildError("Background Blender builds are not available here.", "not_started")
        if not str(script or "").strip():
            raise BuildError("The build script is empty.", "failed")
        directory = Path(folder)
        directory.mkdir(parents=True, exist_ok=True)
        job = BuildJob(owner=str(owner or ""), label=str(label or ""), script=str(script), folder=directory,
                       stop=stop or threading.Event(), timeout=min(max(float(timeout), 0.1), MAX_TIMEOUT_SECONDS),
                       expected=expected, on_progress=on_progress, pool=self,
                       heartbeat_root=str(heartbeat_root or ""), heartbeat_actor=str(heartbeat_actor or ""))
        with self._lock:
            if self._closed:
                raise BuildError("Background Blender builds are shutting down with Blender.", "not_started")
            waiting = self._queues.get(job.owner)
            if waiting is None:
                # An owner with nothing waiting has not had a turn yet: it goes first.
                waiting = self._queues[job.owner] = deque()
                self._turns.appendleft(job.owner)
            waiting.append(job)
        self._pump()
        return job

    def running(self) -> int:
        with self._lock:
            return len(self._running)

    def queued(self, owner: str | None = None) -> int:
        with self._lock:
            if owner is not None:
                return len(self._queues.get(owner, ()))
            return sum(len(waiting) for waiting in self._queues.values())

    def worker_pids(self) -> tuple[int, ...]:
        """The resident worker processes, for diagnostics and tests."""
        with self._lock:
            return tuple(lane.process.pid for lane in self._lanes if lane.process.poll() is None)

    def withdraw(self, job: BuildJob) -> bool:
        """Take a job that has not started out of the queue; it fails as cancelled."""
        with self._lock:
            waiting = self._queues.get(job.owner)
            if job.state != "queued" or waiting is None or job not in waiting:
                return False
            waiting.remove(job)
            if not waiting:
                del self._queues[job.owner]
                self._turns.remove(job.owner)
            job.state = "done"
        job.future.set_exception(BuildError(_CANCELLED, "cancelled", stopped=True))
        return True

    def shutdown(self) -> None:
        """Refuse new jobs, cancel the waiting ones and stop every worker process."""
        with self._lock:
            self._closed = True
            waiting = [job for queue_ in self._queues.values() for job in queue_]
            lanes, self._lanes = list(self._lanes), []
        for job in waiting:
            self.withdraw(job)
        for lane in lanes:
            # A busy worker is in the middle of a script: it goes at once, an idle one ends on its own.
            (_kill if lane.busy else _stop)(lane.process)

    # ------------------------------------------------------------------ queue

    def _next(self) -> BuildJob | None:
        # Called with the lock held: the owner at the front of the turn order runs one job,
        # then goes to the back if it has more.
        while self._turns:
            owner = self._turns.popleft()
            waiting = self._queues.get(owner)
            if not waiting:
                self._queues.pop(owner, None)
                continue
            job = waiting.popleft()
            if waiting:
                self._turns.append(owner)
            else:
                del self._queues[owner]
            return job
        return None

    def _pump(self) -> None:
        started: list[BuildJob] = []
        with self._lock:
            while not self._closed and len(self._running) < self.size:
                job = self._next()
                if job is None:
                    break
                job.state = "running"
                job.started_at = time.monotonic()
                self._running.add(job)
                started.append(job)
        for job in started:
            threading.Thread(target=self._work, args=(job,), name="iho-background-build", daemon=True).start()

    def _work(self, job: BuildJob) -> None:
        lane: _Lane | None = None
        unsubscribe = None
        if job.heartbeat_root:
            HEARTBEAT.beat(job.heartbeat_root, job.heartbeat_lane, HEARTBEAT_BUILD, "", actor=job.heartbeat_actor,
                           name=job.label)
            # "Skip" on a quiet build stops it like the stop button; "wait" restarts its quiet time (read in _run).
            unsubscribe = HEARTBEAT.on_action(job.heartbeat_root, job.heartbeat_lane,
                                              lambda action: action == SKIP and job.stop.set())
        try:
            if job.stop.is_set():
                raise BuildError(_CANCELLED, "cancelled", stopped=True)
            while True:
                # Starting a worker is not silence; a restart's red mark stays until the fresh one speaks.
                with (HEARTBEAT.holding(job.heartbeat_root, job.heartbeat_lane) if job.heartbeat_root
                      else nullcontext()):
                    lane = self._acquire()
                try:
                    result = self._run(job, lane)
                except BuildError as error:
                    if error.reason != "stalled" or job.restarts >= STALL_RESTARTS or job.stop.is_set():
                        raise
                    # _run dropped the hung process; the job starts over in a fresh one.
                    job.restarts += 1
                    lane = None
                    if job.heartbeat_root:
                        HEARTBEAT.mark(job.heartbeat_root, job.heartbeat_lane, STALLED, _RESTART_NOTE)
                    logger.warning("Background build %s stalled; running it again in a fresh Blender (%d/%d)",
                                   job.id[:8], job.restarts, STALL_RESTARTS)
                    continue
                break
        except BaseException as exc:  # A worker thread reports every failure to its waiter.
            if isinstance(exc, BuildError):
                error = exc
            else:
                logger.exception("Background build failed unexpectedly")
                error = BuildError(f"Background build failed: {exc}", "crashed")
            with self._lock:
                self._running.discard(job)
                job.state = "done"
            self._close_lane(job, unsubscribe)
            job.future.set_exception(error)
        else:
            with self._lock:
                self._running.discard(job)
                job.state = "done"
            self._close_lane(job, unsubscribe)
            job.future.set_result(result)
        finally:
            if lane is not None:
                self._release(lane)
        self._pump()

    @staticmethod
    def _close_lane(job: BuildJob, unsubscribe: Callable[[], None] | None) -> None:
        """The job's heartbeat lane closes before its waiter hears the outcome."""
        if unsubscribe is not None:
            unsubscribe()
            HEARTBEAT.done(job.heartbeat_root, job.heartbeat_lane)

    # ------------------------------------------------------------------ workers

    def _acquire(self) -> _Lane:
        with self._lock:
            for lane in self._lanes:
                if not lane.busy and lane.process.poll() is None:
                    lane.busy = True
                    return lane
            self._lanes = [lane for lane in self._lanes if lane.process.poll() is None]
        # Spawning waits for the worker's READY (up to a minute): do it without the pool lock so
        # cancel, running() and shutdown() stay responsive.
        lane = self._spawn()
        with self._lock:
            closed = self._closed
            if not closed:
                lane.busy = True
                self._lanes.append(lane)
        if closed:
            _stop(lane.process)
            raise BuildError("Background Blender builds are shutting down with Blender.", "not_started")
        return lane

    def _release(self, lane: _Lane) -> None:
        with self._lock:
            lane.busy = False
            if lane.process.poll() is not None and lane in self._lanes:
                # A worker that died stays out of the pool; the next job starts a fresh one.
                self._lanes.remove(lane)

    def _spawn(self) -> _Lane:
        """Start one worker and wait for its READY; raises :class:`BuildError` when it cannot start."""
        options = {}
        if sys.platform == "win32":
            options["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
        try:
            process = subprocess.Popen(self._command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                                       bufsize=1, **options)
        except OSError as error:
            logger.warning("Could not start a background Blender worker: %s", error)
            raise BuildError(f"Could not start a background Blender process: {error}", "not_started") from error
        if sys.platform != "win32":
            try:
                os.setpriority(os.PRIO_PROCESS, process.pid, 10)
            except OSError:
                pass
        lane = _Lane(process, queue.SimpleQueue(), deque(maxlen=_TAIL_LINES))
        threading.Thread(target=self._read_lines, args=(lane,), name="iho-background-build-output",
                         daemon=True).start()
        try:
            message = lane.lines.get(timeout=self._start_seconds)
        except queue.Empty:
            message = None
        if not message or message[0] != "READY":
            _stop(process)
            self._disabled = "The background Blender worker did not start"
            raise BuildError(self._disabled, "not_started", log="\n".join(lane.tail))
        return lane

    @staticmethod
    def _read_lines(lane: _Lane) -> None:
        stream = lane.process.stdout
        try:
            for line in stream:
                if line.startswith(PROTOCOL):
                    kind, _, body = line[len(PROTOCOL):].partition(" ")
                    try:
                        payload = json.loads(body)
                    except ValueError:
                        continue
                    if isinstance(payload, dict):
                        lane.lines.put((kind.strip(), payload))
                else:
                    lane.tail.append(line.rstrip("\n"))
        except (OSError, ValueError):  # The pipe broke with its process.
            pass
        finally:
            # Only this thread reads the pipe: it closes it once the worker has gone.
            lane.lines.put(None)
            try:
                stream.close()
            except OSError:
                pass

    def _run(self, job: BuildJob, lane: _Lane) -> BuildResult:
        if job.stop.is_set():
            # Stopped while its worker started: the worker has not seen the script and stays for the next job.
            raise BuildError(_CANCELLED, "cancelled", stopped=True)
        process = lane.process
        try:
            process.stdin.write(json.dumps({"id": job.id, "script": job.script, "path": str(job.path)},
                                           ensure_ascii=False) + "\n")
            process.stdin.flush()
        except (OSError, ValueError) as error:
            self._drop(lane)
            raise BuildError(f"The background Blender process stopped: {error}", "crashed",
                             log="\n".join(lane.tail)) from error
        deadline = time.monotonic() + job.timeout
        heard = time.monotonic()
        check = _Liveness()
        while True:
            if self._stalled(job, lane, heard, check):
                self._drop(lane)
                logger.warning("Background build %s: no heartbeat for %.0f s and its CPU time did not move",
                               job.id[:8], time.monotonic() - heard)
                raise BuildError(f"The background Blender process stopped answering for {self._stall_seconds:.0f} s.",
                                 "stalled", log="\n".join(lane.tail))
            if job.stop.is_set():
                # A running script cannot be interrupted safely; its process goes, the next job gets a new one.
                self._drop(lane)
                raise BuildError(_CANCELLED, "cancelled", stopped=True, log="\n".join(lane.tail))
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._drop(lane)
                raise BuildError(f"The background build timed out after {job.timeout:.0f} s.", "timeout",
                                 log="\n".join(lane.tail))
            try:
                message = lane.lines.get(timeout=min(_WAIT_POLL_SECONDS, remaining))
            except queue.Empty:
                continue
            if message is None:
                self._drop(lane)
                raise BuildError("The background Blender process stopped unexpectedly.", "crashed",
                                 log="\n".join(lane.tail))
            kind, payload = message
            if str(payload.get("id", "")) != job.id:
                continue
            heard = time.monotonic()
            if job.heartbeat_root:
                # A "busy" note from a silent stretch goes once the worker speaks again.
                HEARTBEAT.beat(job.heartbeat_root, job.heartbeat_lane, HEARTBEAT_BUILD, "" if check.noted else None)
            check.reset()
            if kind == "HEARTBEAT":
                continue
            if kind == "PROGRESS":
                self._progress(job, payload)
                continue
            if kind != "RESULT":
                continue
            if payload.get("error"):
                raise BuildError(str(payload["error"]), "failed",
                                 log=str(payload.get("traceback", "")) or "\n".join(lane.tail))
            return self._result(payload, lane)

    def _stalled(self, job: BuildJob, lane: _Lane, heard: float, check: _Liveness) -> bool:
        """No word for the stall time and no CPU time spent since the slow mark: the process hangs.

        A worker whose CPU time cannot be read is never judged hung (its timeout still applies).
        """
        now = time.monotonic()
        if job.heartbeat_root:
            heard = max(heard, HEARTBEAT.waited_at(job.heartbeat_root, job.heartbeat_lane))
        quiet = now - heard
        if quiet < self._slow_seconds:
            check.reset()
            return False
        if check.cpu is None and not check.unreadable:
            # The slow mark: the CPU time the stall check compares against.
            check.cpu, check.at = self._cpu_seconds(lane.process), now
            check.unreadable = check.cpu is None
            return False
        if check.unreadable or quiet < self._stall_seconds or now - check.at < self._stall_seconds - self._slow_seconds:
            return False
        cpu = self._cpu_seconds(lane.process)
        if cpu is None:
            check.unreadable = True
            return False
        if cpu - check.cpu >= _CPU_MOVED_SECONDS:
            # Busy in a long call that silences the heartbeat thread: alive; look again later.
            check.cpu, check.at = cpu, now
            if job.heartbeat_root:
                HEARTBEAT.beat(job.heartbeat_root, job.heartbeat_lane, HEARTBEAT_BUILD, _BUSY_NOTE)
                check.noted = True
            return False
        return True

    @staticmethod
    def _progress(job: BuildJob, payload: dict) -> None:
        if job.on_progress is None:
            return
        try:
            current = int(payload.get("current", 0))
            total = max(1, int(payload.get("total", 1)))
            job.on_progress(current, total, str(payload.get("note", "")))
        except Exception:
            logger.exception("Background build progress observer failed")

    def _result(self, payload: dict, lane: _Lane) -> BuildResult:
        path = Path(str(payload.get("path", "")))
        if not path.is_file():
            raise BuildError("The background build saved no result file.", "crashed", log="\n".join(lane.tail))
        bounds = payload.get("bounds_m")
        valid = (isinstance(bounds, list) and len(bounds) == 2
                 and all(isinstance(corner, list) and len(corner) == 3
                         and all(type(value) in (int, float) for value in corner) for corner in bounds))
        names = payload.get("names")
        objects = payload.get("objects")
        unit = payload.get("unit_m")
        seconds = payload.get("seconds")
        warnings = payload.get("warnings")
        return BuildResult(path=path, objects=objects if type(objects) is int else 0,
                           names=tuple(str(name) for name in names) if isinstance(names, list) else (),
                           bounds_m=[[float(value) for value in corner] for corner in bounds] if valid else None,
                           unit_m=float(unit) if type(unit) in (int, float) and unit > 0 else 1.0,
                           seconds=float(seconds) if type(seconds) in (int, float) else 0.0,
                           log="\n".join(lane.tail),
                           warnings=tuple(str(item) for item in (warnings if isinstance(warnings, list) else ())
                                          if isinstance(item, str)))

    def _drop(self, lane: _Lane) -> None:
        """Remove a worker whose job timed out, was stopped or died; the next job starts a fresh one."""
        with self._lock:
            if lane in self._lanes:
                self._lanes.remove(lane)
            lane.busy = False
        _kill(lane.process)


@dataclass
class _Liveness:
    """The CPU time a quiet worker had at its slow mark."""

    cpu: float | None = None
    at: float = 0.0
    unreadable: bool = False
    # The lane shows the "busy" note.
    noted: bool = False

    def reset(self) -> None:
        self.cpu, self.at, self.unreadable, self.noted = None, 0.0, False, False


def _clock_seconds(text: str) -> float | None:
    """``ps -o time=``: ``[[dd-]hh:]mm:ss[.cc]``."""
    days, _, clock = text.strip().rpartition("-")
    try:
        total = 0.0
        for part in clock.split(":"):
            total = total * 60 + float(part)
        return total + (float(days) * 86400 if days else 0.0)
    except ValueError:
        return None


def process_cpu_seconds(process: subprocess.Popen) -> float | None:
    """User plus system CPU seconds a running process has used; None when they cannot be read here."""
    if process.poll() is not None:
        return None
    pid = process.pid
    stat = Path(f"/proc/{pid}/stat")
    if stat.is_file():
        try:
            fields = stat.read_text().rpartition(")")[2].split()
            return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
        except (OSError, ValueError, IndexError):
            return None
    if sys.platform == "win32":
        return _windows_cpu_seconds(pid)
    try:
        output = subprocess.run(["ps", "-o", "time=", "-p", str(pid)], capture_output=True, text=True, timeout=5,
                                check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return _clock_seconds(output) if output.strip() else None


def _windows_cpu_seconds(pid: int) -> float | None:
    kernel = ctypes.windll.kernel32
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        # Creation, exit, kernel and user times, each a FILETIME (100 ns ticks in 64 bits).
        times = [ctypes.c_ulonglong() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(item) for item in times)):
            return None
        return (times[2].value + times[3].value) / 1e7
    finally:
        kernel.CloseHandle(handle)


def _stop(process: subprocess.Popen) -> None:
    """An idle worker ends on its own once its stdin closes; one that does not is killed."""
    try:
        process.stdin.close()
    except (OSError, ValueError):
        pass
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        _kill(process)


def _kill(process: subprocess.Popen) -> None:
    """A worker still running a script cannot be interrupted safely: it is killed at once."""
    try:
        process.kill()
        process.wait(timeout=3)
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        process.stdin.close()
    except (OSError, ValueError):
        pass


_POOL_LOCK = threading.Lock()
_POOL: BlenderWorkerPool | None = None


def pool() -> BlenderWorkerPool:
    """The process-wide pool, sized for this host on first use."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is None or _POOL.closed:
            _POOL = BlenderWorkerPool(pool_size())
        return _POOL


def shutdown_pool() -> None:
    global _POOL
    with _POOL_LOCK:
        current, _POOL = _POOL, None
    if current is not None:
        current.shutdown()


def submit(
    script: str,
    folder: Path,
    *,
    owner: str,
    stop: threading.Event | None = None,
    label: str = "",
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    expected: int | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    heartbeat_root: str = "",
    heartbeat_actor: str = "",
) -> BuildJob:
    return pool().submit(script, folder, owner=owner, stop=stop, label=label, timeout=timeout,
                         expected=expected, on_progress=on_progress, heartbeat_root=heartbeat_root,
                         heartbeat_actor=heartbeat_actor)


__all__ = [
    "BUILD_COLLECTION", "BuildError", "BuildJob", "BuildResult", "BlenderWorkerPool",
    "DEFAULT_TIMEOUT_SECONDS", "MAX_TIMEOUT_SECONDS", "SLOW_SECONDS", "STALL_SECONDS", "available", "binary",
    "blender_command", "pool", "pool_size", "process_cpu_seconds", "set_binary", "shutdown_pool", "submit",
]

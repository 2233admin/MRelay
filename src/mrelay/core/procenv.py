"""The only module allowed to start processes or use ctypes (Windows Job Object)."""

from __future__ import annotations

import contextlib
import os
import signal
import subprocess
import sys
import threading
import weakref
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import audit

# Windows Job Object (only ctypes user). Adapted from Tripo InfHeartOS windows_job.py, GPL-3.0.

BASE_ENV = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "WINDIR",
        "COMSPEC",
        "TEMP",
        "TMP",
        "TMPDIR",
        "HOME",
        "USERPROFILE",
        "LOCALAPPDATA",
        "APPDATA",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
    }
)


class ProcessDenied(PermissionError):
    pass


_JOB_KILL_ON_CLOSE = 0x2000
_JOB_LIMIT_CLASS = 9
_PROCESS_TERMINATE = 0x0001
_PROCESS_SET_QUOTA = 0x0100


class KillOnCloseJob:
    """Windows Job Object owning a process tree; closing the handle kills every member."""

    def __init__(self, handle: int) -> None:
        self._handle: int | None = handle
        self._lock = threading.Lock()

    @classmethod
    def attach(cls, pid: int) -> KillOnCloseJob | None:
        if sys.platform != "win32":
            return None
        import ctypes
        from ctypes import wintypes

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        kernel.CreateJobObjectW.restype = wintypes.HANDLE
        kernel.OpenProcess.restype = wintypes.HANDLE
        job = kernel.CreateJobObjectW(None, None)
        if not job:
            raise OSError(ctypes.get_last_error(), "CreateJobObjectW failed")  # type: ignore[attr-defined]
        try:
            info = _extended_limits()
            info.BasicLimitInformation.LimitFlags = _JOB_KILL_ON_CLOSE
            if not kernel.SetInformationJobObject(
                job, _JOB_LIMIT_CLASS, ctypes.byref(info), ctypes.sizeof(info)
            ):
                raise OSError(ctypes.get_last_error(), "SetInformationJobObject failed")  # type: ignore[attr-defined]
            process = kernel.OpenProcess(_PROCESS_TERMINATE | _PROCESS_SET_QUOTA, False, pid)
            if not process:
                raise OSError(ctypes.get_last_error(), "OpenProcess failed")  # type: ignore[attr-defined]
            try:
                if not kernel.AssignProcessToJobObject(job, process):
                    raise OSError(ctypes.get_last_error(), "AssignProcessToJobObject failed")  # type: ignore[attr-defined]
            finally:
                kernel.CloseHandle(process)
        except BaseException:
            kernel.CloseHandle(job)
            raise
        return cls(int(job))

    def close(self) -> None:
        import ctypes
        from ctypes import wintypes

        with self._lock:
            handle, self._handle = self._handle, None
        if handle is not None:
            ctypes.WinDLL("kernel32").CloseHandle(wintypes.HANDLE(handle))  # type: ignore[attr-defined]


def _extended_limits():
    import ctypes
    from ctypes import wintypes

    class Basic(ctypes.Structure):
        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_longlong),
            ("PerJobUserTimeLimit", ctypes.c_longlong),
            ("LimitFlags", wintypes.DWORD),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", wintypes.DWORD),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", wintypes.DWORD),
            ("SchedulingClass", wintypes.DWORD),
        ]

    class IoCounters(ctypes.Structure):
        _fields_ = [(name, ctypes.c_ulonglong) for name in ("r", "rt", "w", "wt", "o", "ot")]

    class Extended(ctypes.Structure):
        _fields_ = [
            ("BasicLimitInformation", Basic),
            ("IoInfo", IoCounters),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    return Extended()


_JOBS: weakref.WeakKeyDictionary[subprocess.Popen, KillOnCloseJob] = weakref.WeakKeyDictionary()


@dataclass(frozen=True)
class Policy:
    programs: frozenset[Path] = frozenset()
    log_path: Path | None = None


def build_env(
    source: Mapping[str, str], extra: Mapping[str, str] | None = None, allow: frozenset[str] = frozenset()
) -> dict[str, str]:
    names = {name.upper() for name in BASE_ENV | allow}
    env = {key: value for key, value in source.items() if key.upper() in names}
    env.update({str(k): str(v) for k, v in (extra or {}).items()})
    return env


def resolve(policy: Policy, program: str | os.PathLike) -> Path:
    path = Path(program)
    if not path.is_absolute():
        raise ProcessDenied(f"program must be an absolute path: {program}")
    given, path = Path(os.path.abspath(path)), path.resolve()
    if path not in {p.resolve() for p in policy.programs}:
        raise ProcessDenied(f"program is not registered: {path}")
    if not path.is_file():
        raise ProcessDenied(f"program does not exist: {path}")
    # The python of an environment is a link on Linux: started as what it points to, it knows none of its
    # packages. Only a link that was registered itself is started as it is.
    return given if given in policy.programs else path


def spawn(
    policy: Policy,
    argv: Sequence[str],
    *,
    feature: str,
    env_extra: Mapping[str, str] | None = None,
    env_allow: frozenset[str] = frozenset(),
    cwd: Path | None = None,
    source_env: Mapping[str, str] | None = None,
    quiet: bool = False,
) -> subprocess.Popen:
    if not argv:
        raise ProcessDenied("empty command")
    record = {"feature": feature, "program": str(argv[0]), "argc": len(argv)}
    try:
        program = resolve(policy, argv[0])
    except ProcessDenied as error:
        audit.append(policy.log_path, {**record, "decision": "denied", "reason": str(error)})
        raise
    env = build_env(os.environ if source_env is None else source_env, env_extra, env_allow)
    win = sys.platform == "win32"
    proc = subprocess.Popen(
        [str(program), *map(str, argv[1:])],
        cwd=cwd,
        env=env,
        shell=False,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL if quiet else subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=not win,
        creationflags=subprocess.CREATE_NO_WINDOW if win else 0,
    )
    job = KillOnCloseJob.attach(proc.pid)
    if job is not None:
        _JOBS[proc] = job
    audit.append(policy.log_path, {**record, "decision": "allowed", "pid": proc.pid, "env_keys": sorted(env)})
    return proc


def stop(proc: subprocess.Popen, timeout: float = 2.0) -> int | None:
    """Close stdin, wait, then kill the whole tree. Safe to call more than once."""
    if proc.stdin and not proc.stdin.closed:
        with contextlib.suppress(OSError):
            proc.stdin.close()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        proc.wait()
    for stream in (proc.stdout, proc.stderr):
        if stream is not None and not stream.closed:
            stream.close()
    job = _JOBS.pop(proc, None)
    if job is not None:
        job.close()
    return proc.returncode


def _kill_tree(proc: subprocess.Popen) -> None:
    if sys.platform == "win32":
        proc.kill()
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)

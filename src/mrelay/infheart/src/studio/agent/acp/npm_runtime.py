"""Prepare the published ACP adapter in npx's cache before starting its protocol."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

from .client import ACPError


def _stop_npm(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(process.pid, signal.SIGKILL)
        else:
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], check=False, timeout=3.0,
                           stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=subprocess.CREATE_NO_WINDOW)
    except (OSError, subprocess.TimeoutExpired):
        pass
    if process.poll() is None:
        process.kill()
    process.wait(timeout=3.0)


def prepare_npm_adapter(command: str, package: str, env: dict[str, str], cwd: Path,
                        cancel: threading.Event, current: Callable[[], bool], timeout: float) -> None:
    """Ask npm to resolve and install the same package and cache used by the real launch."""
    if cancel.is_set() or not current():
        raise ACPError("Cancelled")
    process = subprocess.Popen(
        [command, "--yes", "--prefer-offline", f"--package={package}", "--", "node", "--version"],
        cwd=cwd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=os.name == "posix",
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    deadline = time.monotonic() + timeout
    try:
        while process.poll() is None:
            if cancel.wait(0.1) or not current():
                raise ACPError("Cancelled")
            if time.monotonic() >= deadline:
                raise ACPError(f"npm timed out while preparing {package}. Check the npm registry and proxy settings.")
        if process.returncode:
            raise ACPError(f"npm could not prepare {package} (exit code {process.returncode}). "
                           "Check the npm registry and proxy settings.")
    finally:
        _stop_npm(process)

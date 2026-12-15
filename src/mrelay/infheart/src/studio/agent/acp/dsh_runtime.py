"""Install DeepSeek's pinned standalone CLI for ACP."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import threading

from ......core.requests_gate import RequestException

from ....logger import logger
from ....network import get_session
from ...assets.paths import app_cache_dir
from ...core.download_stream import ArchiveObserver, ArchiveProgress, DownloadCancelled
from ..mcp.archive_download import ArchiveDownloadError, archive_lock, download_archive
from ..mcp.runtime_install import extract_archive, node_platform, probe_version


BUNDLED_VERSION = "0.2.2-rc.2"


@dataclass(frozen=True)
class _Wheel:
    tag: str
    pypi_path: str
    sha256: str
    executable: str


# Official deepseek-harness-runtime-bin 0.2.2rc2 wheels include the native CLI and its sidecars.
_WHEELS = {
    "darwin-arm64": _Wheel(
        "macosx_14_0_arm64",
        "27/3c/3af58301dc7a71e5deb7807fa7f084c82609feca777ee0c3696ce80f27f1",
        "76ac8fe84e6999e14a2229e20cbcaa819dc22b5bfaa40abb0fe810db8a31abc7",
        "deepseek-harness-sdk-runtime-macos-arm64",
    ),
    "win-x64": _Wheel(
        "win_amd64",
        "4e/87/cc1080f32f3835637d93d265ff94d2b24a1ec6b96780894a7e7eeb0a0b5a",
        "a791af95a97be205a73354c6819e95b5fe2ff40a57ef8a78d53c188ee33e9aea",
        "deepseek-harness-sdk-runtime-win-x64.exe",
    ),
}


def dsh_platform_problem() -> str:
    if node_platform()[0] not in _WHEELS:
        return "DeepSeek Harness automatic installation is unavailable on this platform."
    if sys.platform == "darwin":
        major = platform.mac_ver()[0].partition(".")[0]
        if major.isdecimal() and int(major) < 14:
            return "DeepSeek Harness automatic installation requires macOS 14 or newer."
    return ""


def _checked_executable(path: Path, env: dict[str, str]) -> Path | None:
    if not path.is_file() or not path.with_name(f"{path.stem}-rg{path.suffix}").is_file():
        return None
    if sys.platform == "darwin" and not path.with_name(f"{path.name}-spawn-helper").is_file():
        return None
    try:
        return path if probe_version(path, env, include_suffix=True) == BUNDLED_VERSION else None
    except RuntimeError:
        return None


def cached_dsh(env: dict[str, str]) -> Path | None:
    target, _ = node_platform()
    wheel = _WHEELS.get(target)
    if wheel is None:
        return None
    executable = app_cache_dir("dsh-acp") / BUNDLED_VERSION / target / wheel.executable
    return _checked_executable(executable, env)


def install_dsh(env: dict[str, str], cancel: threading.Event, report: ArchiveObserver) -> Path:
    if problem := dsh_platform_problem():
        raise RuntimeError(problem)
    target, _ = node_platform()
    wheel = _WHEELS[target]
    installation = app_cache_dir("dsh-acp") / BUNDLED_VERSION / target
    installation.parent.mkdir(parents=True, exist_ok=True)
    report(ArchiveProgress("waiting"))
    with archive_lock(installation.with_suffix(".lock"), cancel):
        if executable := _checked_executable(installation / wheel.executable, env):
            return executable
        filename = f"deepseek_harness_runtime_bin-0.2.2rc2-py3-none-{wheel.tag}.whl"
        url = f"https://files.pythonhosted.org/packages/{wheel.pypi_path}/{filename}"
        logger.info("[ACP] Downloading DeepSeek Harness %s (%s)", BUNDLED_VERSION, filename)
        try:
            with get_session() as session:
                archive = download_archive(session, url, filename, wheel.sha256, app_cache_dir("runtime-downloads"),
                                           cancel, report)
        except (ArchiveDownloadError, RequestException, OSError) as exc:
            raise RuntimeError(f"Could not download DeepSeek Harness. {exc}") from exc
        report(ArchiveProgress("installing"))
        if cancel.is_set():
            raise DownloadCancelled("Canceled")
        # Stage beside the destination so Windows and macOS can publish the complete directory atomically.
        with tempfile.TemporaryDirectory(dir=installation.parent) as staging:
            folder = Path(staging)
            extract_archive(archive, folder)
            runtime = folder / "deepseek_harness_runtime" / "runtime"
            if sys.platform != "win32" and runtime.is_dir():
                for binary in runtime.iterdir():
                    if binary.is_file():
                        binary.chmod(0o755)
            if _checked_executable(runtime / wheel.executable, env) is None:
                raise RuntimeError("The downloaded DeepSeek Harness could not start or has an incomplete runtime.")
            if cancel.is_set():
                raise DownloadCancelled("Canceled")
            if installation.exists():
                shutil.rmtree(installation)
            runtime.replace(installation)
    return installation / wheel.executable

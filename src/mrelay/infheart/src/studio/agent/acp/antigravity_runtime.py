"""Find a compatible agy or install Google's pinned native CLI."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
import platform
import sys
import tempfile
import threading

from ......core.requests_gate import RequestException

from ....logger import logger
from ....network import get_session
from ...assets.paths import app_cache_dir
from ...core.download_stream import ArchiveObserver, ArchiveProgress
from ..mcp.archive_download import ArchiveDownloadError, download_archive
from ..mcp.runtime_install import extract_archive, node_platform, probe_version


MINIMUM_VERSION = (1, 5, 26)
BUNDLED_VERSION = "1.5.27"
_RELEASES = {
    "win-x64": (
        "agy_cli_windows_x64.zip",
        "594a332fc9cc3925c0f4ef2fde72e1a2f7503522cf79ae0afc135273353f2bd4",
    ),
    "darwin-arm64": (
        "agy_cli_mac_arm64.tar.gz",
        "911dbc2c047cda9bf7fd70e383fe4d6f6ca57d051d17104a1b357ed70ba4ac18",
    ),
}
_INSTALL_LOCK = threading.Lock()
_DISABLE_UPDATER = "AGY_CLI_DISABLE_AUTO_UPDATE"


@dataclass(frozen=True)
class AntigravityCLI:
    path: Path
    version: str
    managed: bool = False

    @property
    def compatible(self) -> bool:
        return tuple(map(int, self.version.split("."))) >= MINIMUM_VERSION


def antigravity_platform_problem() -> str:
    if node_platform()[0] not in _RELEASES:
        return "Antigravity CLI installation is unavailable on this platform."
    if sys.platform == "darwin":
        major = platform.mac_ver()[0].partition(".")[0]
        if major.isdecimal() and int(major) < 12:
            return "Antigravity CLI requires macOS 12 or newer."
    return ""


def _bundled_path() -> Path:
    name = "agy.exe" if sys.platform == "win32" else "agy"
    return app_cache_dir("antigravity-acp") / BUNDLED_VERSION / node_platform()[0] / name


def _managed_env(env: Mapping[str, str]) -> dict[str, str]:
    return {**{key: value for key, value in env.items() if key.upper() != _DISABLE_UPDATER},
            _DISABLE_UPDATER: "true"}


def _local_candidates(command: str | None, env: Mapping[str, str]) -> Iterator[Path]:
    if command:
        yield Path(command).expanduser()
    if sys.platform == "win32":
        if local_app_data := env.get("LOCALAPPDATA"):
            yield Path(local_app_data) / "agy" / "bin" / "agy.exe"
    else:
        yield Path.home() / ".local" / "bin" / "agy"
        yield Path("/opt/homebrew/bin/agy")
        yield Path("/usr/local/bin/agy")


def _probe(executable: Path, env: dict[str, str]) -> str:
    try:
        return probe_version(executable, env)
    except (OSError, RuntimeError):
        return ""


def find_antigravity(command: str | None, env: dict[str, str], cancel: threading.Event) -> AntigravityCLI | None:
    outdated: AntigravityCLI | None = None
    seen: set[Path] = set()
    for candidate in _local_candidates(command, env):
        if cancel.is_set():
            raise RuntimeError("Canceled")
        if sys.platform == "win32" and candidate.suffix.lower() != ".exe":
            continue
        try:
            executable = candidate.resolve(strict=True)
        except OSError:
            continue
        if executable in seen or not executable.is_file():
            continue
        seen.add(executable)
        version = _probe(executable, env)
        if version:
            cli = AntigravityCLI(executable, version)
            if cli.compatible:
                return cli
            if outdated is None:
                outdated = cli
    bundled = _bundled_path()
    if cancel.is_set():
        raise RuntimeError("Canceled")
    if bundled.is_file() and _probe(bundled, _managed_env(env)) == BUNDLED_VERSION:
        return AntigravityCLI(bundled, BUNDLED_VERSION, managed=True)
    return outdated


def _download(name: str, checksum: str, cancel: threading.Event, report: ArchiveObserver) -> Path:
    url = f"https://github.com/google-antigravity/antigravity-cli/releases/download/{BUNDLED_VERSION}/{name}"
    try:
        with get_session() as session:
            return download_archive(session, url, name, checksum, app_cache_dir("runtime-downloads"), cancel, report)
    except (ArchiveDownloadError, RequestException, OSError) as exc:
        raise RuntimeError(f"Could not download Antigravity CLI. {exc}") from exc


def _install(env: dict[str, str], cancel: threading.Event, report: ArchiveObserver) -> Path:
    target = _bundled_path()
    name, checksum = _RELEASES[node_platform()[0]]
    while not _INSTALL_LOCK.acquire(timeout=0.1):
        if cancel.is_set():
            raise RuntimeError("Canceled")
    try:
        if cancel.is_set():
            raise RuntimeError("Canceled")
        if target.is_file() and _probe(target, env) == BUNDLED_VERSION:
            return target
        logger.info("[ACP] Downloading Antigravity CLI %s (%s)", BUNDLED_VERSION, name)
        archive = _download(name, checksum, cancel, report)
        if cancel.is_set():
            raise RuntimeError("Canceled")
        report(ArchiveProgress("installing"))
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            folder = Path(staging)
            extract_archive(archive, folder)
            executable = folder / ("antigravity.exe" if sys.platform == "win32" else "antigravity")
            if not executable.is_file():
                raise RuntimeError("The Antigravity CLI archive is missing its executable.")
            if sys.platform != "win32":
                executable.chmod(0o755)
            if _probe(executable, env) != BUNDLED_VERSION:
                raise RuntimeError("The downloaded Antigravity CLI could not start or has the wrong version.")
            if cancel.is_set():
                raise RuntimeError("Canceled")
            try:
                executable.replace(target)
            except OSError:
                # Another Blender process may already have published and opened this version.
                if not target.is_file() or _probe(target, env) != BUNDLED_VERSION:
                    raise
    finally:
        _INSTALL_LOCK.release()
    return target


def prepare_antigravity(command: str | None, env: dict[str, str], cancel: threading.Event,
                        report: ArchiveObserver = lambda _state: None) -> tuple[str, dict[str, str]]:
    problem = antigravity_platform_problem()
    if problem:
        raise RuntimeError(problem)
    cli = find_antigravity(command, env, cancel)
    if cancel.is_set():
        raise RuntimeError("Canceled")
    if cli is not None and cli.compatible:
        return str(cli.path), _managed_env(env) if cli.managed else env
    managed = _managed_env(env)
    return str(_install(managed, cancel, report)), managed

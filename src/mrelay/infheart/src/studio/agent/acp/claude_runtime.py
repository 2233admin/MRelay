"""Reuse a compatible Claude Code CLI or cache the pinned standalone adapter."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
import os
from pathlib import Path, PurePosixPath
import shutil
import sys
import tempfile
import threading
from zipfile import ZipFile

from ......core.requests_gate import RequestException

from ....logger import logger
from ....network import get_session
from ...assets.paths import app_cache_dir
from ...core.download_stream import ArchiveObserver, ArchiveProgress
from ..mcp.archive_download import ArchiveDownloadError, download_archive
from ..mcp.runtime_install import node_platform, probe_version
from .profiles import CLAUDE_ACP_VERSION


_MIN_CLAUDE_VERSION = (2, 1, 328)
CLAUDE_NODE_MAJOR = 22
_BUNDLES = {
    "darwin-arm64": (
        "darwin-arm64", "7f2e4e0ab0a6aebccf1a1cf361b32ebc57a98c9f5098e2966beedebca55451b1",
    ),
    "win-x64": (
        "windows-x64", "82ea45790c7d20e744714a43a9ca4434c8e8cb6be2bf68cdf71d15a558c60f39",
    ),
}
_install_lock = threading.Lock()


def _claude_candidates(env: Mapping[str, str]) -> Iterator[Path]:
    configured = env.get("CLAUDE_CODE_EXECUTABLE", "").strip()
    if configured:
        yield Path(configured).expanduser()
    name = "claude.exe" if sys.platform == "win32" else "claude"
    for directory in env.get("PATH", "").split(os.pathsep):
        if directory:
            yield Path(directory) / name
    yield Path.home() / ".local" / "bin" / name
    if sys.platform == "darwin":
        yield Path("/opt/homebrew/bin/claude")
        yield Path("/usr/local/bin/claude")
    elif sys.platform == "win32" and env.get("LOCALAPPDATA"):
        yield Path(env["LOCALAPPDATA"]) / "Microsoft" / "WinGet" / "Links" / name


def installed_claude(env: dict[str, str], cancel: threading.Event) -> Path | None:
    seen: set[Path] = set()
    for candidate in _claude_candidates(env):
        if cancel.is_set():
            raise RuntimeError("Canceled")
        if not candidate.is_absolute() or not candidate.is_file():
            continue
        if sys.platform == "win32" and candidate.suffix.lower() != ".exe":
            continue  # Claude Agent SDK cannot launch a Windows batch shim.
        try:
            cli = candidate.resolve(strict=True)
            if cli in seen:
                continue
            seen.add(cli)
            version = tuple(map(int, probe_version(cli, env).split(".")))
            if version >= _MIN_CLAUDE_VERSION:
                return cli
        except (OSError, RuntimeError):
            continue
    return None


def claude_launch_env(env: Mapping[str, str], cli: Path, *, npm: bool) -> dict[str, str]:
    overrides = {"CLAUDE_CODE_EXECUTABLE": str(cli)}
    if npm:
        # Keep npm's package-run cache separate from installs that include the native CLI.
        overrides.update(npm_config_cache=str(app_cache_dir("claude-acp") / "npm"),
                         npm_config_include="prod", npm_config_omit="optional")
    replaced = {key.lower() for key in overrides}
    return {**{key: value for key, value in env.items() if key.lower() not in replaced}, **overrides}


def _download_bundle(url: str, filename: str, checksum: str, cancel: threading.Event,
                     report: ArchiveObserver) -> Path:
    try:
        with get_session() as session:
            return download_archive(session, url, filename, checksum, app_cache_dir("runtime-downloads"), cancel,
                                    report, range_sessions=get_session)
    except (ArchiveDownloadError, RequestException, OSError) as error:
        raise RuntimeError(f"Could not download Claude Agent. {error}") from error


def cached_bundle() -> Path | None:
    """The standalone Claude Agent downloaded earlier, without downloading it."""
    node_target, _ = node_platform(sys.platform)
    bundle = _BUNDLES.get(node_target)
    if bundle is None:
        return None
    installation = app_cache_dir("claude-acp") / CLAUDE_ACP_VERSION / bundle[0]
    suffix = ".exe" if sys.platform == "win32" else ""
    adapter, cli = installation / f"claude-agent-acp{suffix}", installation / f"claude{suffix}"
    return cli if adapter.is_file() and cli.is_file() else None


def bundle_available() -> bool:
    """Whether this platform has a standalone Claude Agent to download."""
    return node_platform(sys.platform)[0] in _BUNDLES


def bundled_claude(cancel: threading.Event, report: ArchiveObserver = lambda _state: None) -> tuple[Path, Path]:
    node_target, _ = node_platform(sys.platform)
    bundle = _BUNDLES.get(node_target)
    if bundle is None:
        raise RuntimeError("The standalone Claude Agent is unavailable on this platform.")
    target, checksum = bundle
    cache = app_cache_dir("claude-acp")
    installation = cache / CLAUDE_ACP_VERSION / target
    suffix = ".exe" if sys.platform == "win32" else ""
    adapter, cli = installation / f"claude-agent-acp{suffix}", installation / f"claude{suffix}"
    while not _install_lock.acquire(timeout=0.1):
        if cancel.is_set():
            raise RuntimeError("Canceled")
    try:
        if cancel.is_set():
            raise RuntimeError("Canceled")
        if adapter.is_file() and cli.is_file():
            return adapter, cli
        filename = f"claude-agent-acp-{target}.zip"
        url = f"https://github.com/agentclientprotocol/claude-agent-acp/releases/download/v{CLAUDE_ACP_VERSION}/{filename}"
        logger.info("[ACP] Downloading standalone Claude Agent %s for %s", CLAUDE_ACP_VERSION, target)
        archive = _download_bundle(url, filename, checksum, cancel, report)
        if cancel.is_set():
            raise RuntimeError("Canceled")
        report(ArchiveProgress("installing"))
        installation.mkdir(parents=True, exist_ok=True)
        with ZipFile(archive) as package, tempfile.TemporaryDirectory(dir=installation) as staging:
            staged = Path(staging)
            for executable in (adapter, cli):
                entries = [entry for entry in package.infolist() if not entry.is_dir()
                           and PurePosixPath(entry.filename).name == executable.name]
                if len(entries) != 1:
                    raise RuntimeError("The Claude Agent archive is missing a runtime executable.")
                with package.open(entries[0]) as binary, (staged / executable.name).open("wb") as output:
                    shutil.copyfileobj(binary, output)
                if sys.platform != "win32":
                    (staged / executable.name).chmod(0o755)
            if cancel.is_set():
                raise RuntimeError("Canceled")
            for executable in (adapter, cli):
                if not executable.is_file():
                    try:
                        (staged / executable.name).replace(executable)
                    except OSError:
                        if not executable.is_file():
                            raise
    finally:
        _install_lock.release()
    return adapter, cli

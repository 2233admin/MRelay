"""Locate WorkBuddy's bundled launcher on macOS and Windows."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import replace
import os
from pathlib import Path
import re
import secrets
import shutil
import sys

from .profiles import AgentProfile

_CLI_PATH = Path("app.asar.unpacked") / "cli" / "bin" / "codebuddy"
_VERSION = re.compile(r"(?:app-|v)?(\d+)\.(\d+)\.(\d+)(?:-(\d+))?")


def _version_directories(root: Path) -> list[Path]:
    versions: list[tuple[tuple[int, ...], Path]] = []
    try:
        for child in root.iterdir():
            if (match := _VERSION.fullmatch(child.name)) and child.is_dir():
                versions.append((tuple(int(part or 0) for part in match.groups()), child))
    except OSError:
        return []
    return [path for _, path in sorted(versions, reverse=True)]


def _windows_resources(env: Mapping[str, str]) -> Iterator[Path]:
    roots: list[Path] = []
    if override := env.get("WORKBUDDY_APP_PATH"):
        roots.append(Path(override).expanduser())
    for name in ("LOCALAPPDATA", "PROGRAMFILES", "PROGRAMW6432", "PROGRAMFILES(X86)"):
        if directory := env.get(name):
            if name == "LOCALAPPDATA":
                roots.append(Path(directory) / "Programs" / "WorkBuddy")
            roots.append(Path(directory) / "WorkBuddy")
    for root in dict.fromkeys(roots):
        # Recent releases keep the real application in a versioned subdirectory.
        for installation in (*_version_directories(root), *_version_directories(root / "versions"), root):
            yield installation / "resources"


def desktop_workbuddy_cli(env: Mapping[str, str]) -> Path | None:
    if sys.platform == "darwin":
        applications = [Path("/Applications") / "WorkBuddy.app", Path.home() / "Applications" / "WorkBuddy.app"]
        if override := env.get("WORKBUDDY_APP_PATH"):
            applications.insert(0, Path(override).expanduser())
        resources = (app / "Contents" / "Resources" for app in applications)
    elif sys.platform == "win32":
        resources = _windows_resources(env)
    else:
        return None
    return next((cli for folder in resources if (cli := folder / _CLI_PATH).is_file()), None)


def desktop_workbuddy_node(env: Mapping[str, str]) -> Path | None:
    if override := env.get("WORKBUDDY_NODE_PATH"):
        node = Path(override).expanduser()
        if node.is_absolute() and node.is_file():
            return node
    root = Path.home() / ".workbuddy" / "binaries" / "node" / "versions"
    name = "node.exe" if sys.platform == "win32" else "node"
    return next((node for version in _version_directories(root)
                 for node in (version / "bin" / name, version / name) if node.is_file()), None)


def standalone_workbuddy_cli(env: Mapping[str, str]) -> str | None:
    if command := shutil.which("codebuddy", path=env.get("PATH", "")):
        return command
    if sys.platform == "win32":
        if roaming := env.get("APPDATA"):
            if command := shutil.which("codebuddy", path=str(Path(roaming) / "npm")):
                return command
        if local := env.get("LOCALAPPDATA"):
            cli = Path(local) / "codebuddy" / "bin" / "codebuddy.exe"
            if cli.is_file():
                return str(cli)
    return shutil.which("codebuddy", path=str(Path.home() / ".local" / "bin"))


def workbuddy_environment(env: dict[str, str], data_dir: Path) -> dict[str, str]:
    launch_env = {"DISABLE_AUTOUPDATER": "1", **env}
    launch_env.setdefault("CODEBUDDY_CONFIG_DIR", str(data_dir))
    return launch_env


def desktop_workbuddy_launch(profile: AgentProfile, cli: Path, node: Path,
                             env: dict[str, str]) -> tuple[AgentProfile, str, dict[str, str]]:
    env = {**env, "PATH": os.pathsep.join((str(node.parent), env.get("PATH", "")))}
    args = (str(cli), "--acp")
    if (cli.parent.parent / "dist" / "codebuddy-lite-wb.mjs").is_file():
        # WorkBuddy ships the lightweight bundle without the normal ACP entry.
        # --serve starts its ACP stream and binds the companion gateway only to loopback.
        args += ("--serve", "--host", "127.0.0.1", "--port", "0", "--auth", "password")
        env.update(CODEBUDDY_FORCE_LITE_WB_BUNDLE="1", CODEBUDDY_GATEWAY_AUTH="password",
                   CODEBUDDY_GATEWAY_PASSWORD=secrets.token_urlsafe(32))
    command = str(node)
    return replace(profile, command=command, args=args), command, env

"""What each external agent has on this machine: its program, version and a sign of login.

Local checks only: nothing starts the agent, goes online or spends the user's credits. A login is
reported only on positive evidence (a credentials file or an API key in the environment); without it
the first connection tells.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
import os
from pathlib import Path
import re
import shutil
import sys
import threading

from .antigravity_runtime import antigravity_platform_problem, find_antigravity
from .claude_runtime import bundle_available, cached_bundle, installed_claude, probe_version
from .codex_desktop import desktop_cli
from .dsh_runtime import BUNDLED_VERSION as DSH_BUNDLED_VERSION, cached_dsh, dsh_platform_problem
from .profiles import DSH_KEY, AgentProfile
from .workbuddy_runtime import desktop_workbuddy_cli, standalone_workbuddy_cli

# Where to install an agent InfHeartOS cannot prepare itself.
INSTALL_PAGES = {
    "opencode": "https://opencode.ai",
    DSH_KEY: "https://github.com/deepseek-ai/deepseek-harness",
}
# The first 0.2.2 release candidate is the verified ACP baseline.
_DSH_MINIMUM_RELEASE = (0, 2, 2)
DSH_MINIMUM_VERSION = ".".join(map(str, _DSH_MINIMUM_RELEASE)) + "-rc.1"


@dataclass(frozen=True)
class AgentCheck:
    """Local state: installed, auto (managed download), missing, outdated, or unavailable."""

    state: str
    path: str = ""
    version: str = ""
    source: str = ""  # "desktop" | "cli" | "bundled" | "prepared" | "command"
    signed_in: bool | None = None  # None: known at the first connection
    install_page: str = ""
    problem: str = ""
    minimum_version: str = ""


def _version(executable: Path | str, env: Mapping[str, str]) -> str:
    try:
        return probe_version(Path(executable), dict(env))
    except (RuntimeError, OSError, ValueError):  # RuntimeInstallError is a RuntimeError
        return ""


def _which(name: str, env: Mapping[str, str]) -> str:
    return shutil.which(name, path=env.get("PATH", "")) or ""


def resolve_agent_command(profile: AgentProfile, env: Mapping[str, str],
                          resolve: Callable[[str], str | None]) -> str | None:
    command = resolve(profile.command) or _which(profile.command, env)
    if command or profile.key != DSH_KEY or profile.command != "dsh":
        return command or None
    # Blender opened from the desktop may lack the user's CLI directory.
    if sys.platform == "win32":
        appdata = env.get("APPDATA")
        if appdata and (command := shutil.which("dsh", path=str(Path(appdata) / "npm"))):
            return command
        if local_appdata := env.get("LOCALAPPDATA"):
            # DeepSeek Desktop ships this launcher even before the user registers it on PATH.
            launcher = (Path(local_appdata) / "Programs" / "DeepSeek Harness" / "resources"
                        / "runtime" / "cli" / "bin" / "dsh.cmd")
            if launcher.is_file():
                return str(launcher)
        return None
    home = Path.home()
    command = shutil.which("dsh", path=str(home / ".local" / "bin"))
    if command or sys.platform != "darwin":
        return command
    desktop_bin = Path("DeepSeek Harness.app/Contents/Resources/runtime/cli/bin")
    applications = (Path("/Applications"), home / "Applications")
    return shutil.which("dsh", path=os.pathsep.join(str(directory / desktop_bin) for directory in applications))


def dsh_launch_env(command: str, env: dict[str, str]) -> dict[str, str]:
    # The npm launcher can find Node beside it when Blender starts from the desktop.
    cli_directory = str(Path(command).parent)
    path = env.get("PATH", "")
    if cli_directory in path.split(os.pathsep):
        return env
    return {**env, "PATH": os.pathsep.join(filter(None, (path, cli_directory)))}


def _check_local_dsh(command: str, env: dict[str, str]) -> AgentCheck:
    try:
        version = probe_version(Path(command), env, include_suffix=True)
    except (RuntimeError, OSError, ValueError):
        return AgentCheck("unavailable", command, source="command",
                          problem="Could not read the DeepSeek Harness version. Run dsh --version in a terminal.")
    release, _, prerelease = version.partition("+")[0].partition("-")
    installed = tuple(map(int, release.split(".")))
    same_release_supported = installed == _DSH_MINIMUM_RELEASE and (
        not prerelease or re.fullmatch(r"rc\.[1-9][0-9]*", prerelease) is not None
    )
    if installed > _DSH_MINIMUM_RELEASE or same_release_supported:
        return AgentCheck("installed", command, version, "command")
    return AgentCheck("outdated", command, version, "command",
                      install_page=INSTALL_PAGES[DSH_KEY], minimum_version=DSH_MINIMUM_VERSION)


def check_dsh(command: str | None, env: dict[str, str]) -> AgentCheck:
    """Prefer a compatible local command, then the verified managed installation."""
    local = (_check_local_dsh(command, dsh_launch_env(command, env)) if command else
             AgentCheck("missing", install_page=INSTALL_PAGES[DSH_KEY]))
    if local.state == "installed":
        return local
    if problem := dsh_platform_problem():
        return replace(local, problem=local.problem or problem)
    if executable := cached_dsh(env):
        return AgentCheck("installed", str(executable), DSH_BUNDLED_VERSION, "bundled")
    return replace(local, state="auto", install_page="", problem="")


def _has_key(env: Mapping[str, str], *names: str) -> bool:
    return any((env.get(name) or os.environ.get(name) or "").strip() for name in names)


def codex_signed_in(env: Mapping[str, str]) -> bool | None:
    home = Path(env.get("CODEX_HOME") or os.environ.get("CODEX_HOME") or Path.home() / ".codex").expanduser()
    if (home / "auth.json").is_file() or _has_key(env, "OPENAI_API_KEY", "CODEX_API_KEY"):
        return True
    return None


def claude_signed_in(env: Mapping[str, str]) -> bool | None:
    home = Path(env.get("CLAUDE_CONFIG_DIR") or os.environ.get("CLAUDE_CONFIG_DIR") or Path.home() / ".claude")
    if (home.expanduser() / ".credentials.json").is_file() or _has_key(
            env, "ANTHROPIC_API_KEY", "CLAUDE_CODE_OAUTH_TOKEN"):
        return True
    return None


def check_agent(profile: AgentProfile, env: dict[str, str], *, prepared: bool,
                resolve: Callable[[str], str | None] = lambda _command: None) -> AgentCheck:
    """One agent's local state. ``prepared``: it connected before, so npx has its package cached."""
    if profile.uses_codex_npx:
        signed_in = codex_signed_in(env)
        desktop = desktop_cli(env)
        if desktop is not None:
            return AgentCheck("installed", str(desktop), _version(desktop, env), "desktop", signed_in)
        cli = _which("codex", env)
        if cli:
            return AgentCheck("installed", cli, _version(cli, env), "cli", signed_in)
        if prepared:
            return AgentCheck("installed", source="prepared", signed_in=signed_in)
        return AgentCheck("auto", signed_in=signed_in)
    if profile.uses_claude_npx:
        signed_in = claude_signed_in(env)
        cli = installed_claude(env, threading.Event())
        if cli is not None:
            return AgentCheck("installed", str(cli), _version(cli, env), "cli", signed_in)
        bundled = cached_bundle()
        if bundled is not None:
            return AgentCheck("installed", str(bundled), _version(bundled, env), "bundled", signed_in)
        if prepared:
            return AgentCheck("installed", source="prepared", signed_in=signed_in)
        return AgentCheck("auto" if bundle_available() else "missing", signed_in=signed_in)
    if profile.uses_workbuddy_npx:
        if cli := desktop_workbuddy_cli(env):
            return AgentCheck("installed", str(cli), source="desktop")
        if command := standalone_workbuddy_cli(env):
            return AgentCheck("installed", command, _version(command, env), "cli")
        return AgentCheck("installed", source="prepared") if prepared else AgentCheck("auto")
    command = resolve_agent_command(profile, env, resolve)
    if profile.key == DSH_KEY:
        return check_dsh(command, env)
    if profile.is_antigravity:
        problem = antigravity_platform_problem()
        if problem:
            return AgentCheck("missing", problem=problem)
        cli = find_antigravity(command, env, threading.Event())
        if cli is None:
            return AgentCheck("auto")
        state = "installed" if cli.compatible else "auto"
        return AgentCheck(state, str(cli.path), cli.version, "bundled" if cli.managed else "cli")
    if command:
        return AgentCheck("installed", command, source="command")
    return AgentCheck("missing", install_page=INSTALL_PAGES.get(profile.key, ""))


def agent_status(*, loading: bool, error: bool, connected: bool, auth_required: bool,
                 check: AgentCheck | None) -> str:
    """Choose the model list's connection or local availability status."""
    if loading:
        return "connecting"
    if check is not None:
        if check.state in {"outdated", "unavailable"}:
            return check.state
        if check.state == "auto" and check.minimum_version and not connected:
            return "outdated"
    if auth_required:
        return "login"
    if error:
        return "failed"
    if connected:
        return "connected"
    if check is None:
        return "checking"
    return "installed" if check.state == "installed" else "missing"

"""Launch the Codex adapter with an installed desktop app's CLI when available."""
from __future__ import annotations

from collections.abc import Iterator, Mapping
import os
from pathlib import Path
import plistlib
import subprocess
import sys
from xml.parsers.expat import ExpatError

from .profiles import AgentProfile


def _mac_cli_paths() -> Iterator[Path]:
    for applications in (Path("/Applications"), Path.home() / "Applications"):
        for name in ("ChatGPT.app", "Codex.app"):
            contents = applications / name / "Contents"
            try:
                with (contents / "Info.plist").open("rb") as file:
                    info = plistlib.load(file)
            except (OSError, ValueError, plistlib.InvalidFileException, ExpatError):
                continue
            if not isinstance(info, dict) or info.get("CFBundleIdentifier") not in ("com.openai.codex", "com.openai.chat"):
                continue
            resources = contents / "Resources"
            yield resources / "codex-cli" / "CodexCLI.app" / "Contents" / "MacOS" / "codex"
            yield resources / "codex"


def _windows_cli_paths(env: Mapping[str, str]) -> Iterator[Path]:
    local = env.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "OpenAI" / "Codex" / "bin" / "codex.exe"
    system_root = Path(env.get("SYSTEMROOT") or r"C:\Windows")
    if not system_root.is_absolute():
        return
    powershell = system_root / "System32" / "WindowsPowerShell" / "v1.0" / "powershell.exe"
    try:
        result = subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command",
             "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
             "(Get-AppxPackage -Name OpenAI.Codex).InstallLocation"],
            stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", errors="replace",
            check=True, timeout=4, creationflags=subprocess.CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return
    for line in result.stdout.splitlines():
        package = Path(line.strip())
        if package.is_absolute():
            yield package / "app" / "resources" / "codex.exe"


def desktop_cli(env: Mapping[str, str]) -> Path | None:
    """The Codex CLI inside an installed desktop app, if any."""
    if sys.platform == "darwin":
        candidates = _mac_cli_paths()
    elif sys.platform == "win32":
        candidates = _windows_cli_paths(env)
    else:
        return None
    for candidate in candidates:
        try:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate
        except OSError:
            continue
    return None


def desktop_codex_env(profile: AgentProfile, env: Mapping[str, str]) -> dict[str, str] | None:
    """Keep the adapter's small npm dependencies and skip its platform CLI package."""
    if not profile.uses_codex_npx or not profile.npm_adapter_package:
        return None
    if any(key.lower() == "codex_path" and value for key, value in env.items()):
        return None
    npm_cache = env.get("npm_config_cache")
    if not npm_cache:
        return None
    cli = desktop_cli(env)
    if cli is None:
        return None
    # A later launch may need npm's native CLI package. Keep those installs separate.
    overrides = {
        "CODEX_PATH": str(cli),
        "npm_config_cache": str(Path(npm_cache) / "desktop-codex"),
        "npm_config_omit": "optional",
        "npm_config_include": "prod",
    }
    replaced = {key.lower() for key in overrides}
    return {**{key: value for key, value in env.items() if key.lower() not in replaced}, **overrides}

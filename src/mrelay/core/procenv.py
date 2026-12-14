"""The only module allowed to start processes."""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import audit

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
    path = path.resolve()
    if path not in {p.resolve() for p in policy.programs}:
        raise ProcessDenied(f"program is not registered: {path}")
    if not path.is_file():
        raise ProcessDenied(f"program does not exist: {path}")
    return path


def spawn(
    policy: Policy,
    argv: Sequence[str],
    *,
    feature: str,
    env_extra: Mapping[str, str] | None = None,
    env_allow: frozenset[str] = frozenset(),
    cwd: Path | None = None,
    source_env: Mapping[str, str] | None = None,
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
    flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    proc = subprocess.Popen(
        [str(program), *map(str, argv[1:])],
        cwd=cwd,
        env=env,
        shell=False,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=flags,
    )
    audit.append(policy.log_path, {**record, "decision": "allowed", "pid": proc.pid, "env_keys": sorted(env)})
    return proc

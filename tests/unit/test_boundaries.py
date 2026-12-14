import ast
from pathlib import Path

import pytest

from conftest import PACKAGE

NETWORK = {
    "socket",
    "http",
    "urllib.request",
    "urllib3",
    "ssl",
    "ftplib",
    "smtplib",
    "telnetlib",
    "requests",
    "httpx",
    "aiohttp",
    "websocket",
    "websockets",
    "asyncio",
}
PROCESS_MODULES = {"subprocess", "multiprocessing", "pty"}
PROCESS_CALLS = {
    "system",
    "popen",
    "execv",
    "execve",
    "execl",
    "execlp",
    "execvp",
    "execvpe",
    "spawnl",
    "spawnv",
    "spawnve",
    "posix_spawn",
    "startfile",
    "fork",
}
DYNAMIC_MODULES = {"importlib", "pickle", "marshal", "shelve", "runpy", "code", "codeop"}
DYNAMIC_CALLS = {"eval", "exec", "compile", "__import__"}

FILES = sorted(PACKAGE.rglob("*.py"))
# Places allowed to mint egress consent. Adding one is a reviewed change.
# Feature names that can ride a standing permission, and the only files allowed to use them.
STANDING_FEATURES = {"llm.chat": {"generation/llm.py", "blender/prefs.py"}}
CONSENT_SITES = {"core/egress.py", "generation/cloud.py", "generation/ops.py"}
# The only file allowed to listen on a socket. It may import server modules, never client ones.
INGRESS = "core/ingress.py"
OUTBOUND = {"http.client", "urllib", "ssl", "socket", "requests", "urllib3", "httpx", "aiohttp", "ftplib"}
OUTBOUND |= {"smtplib", "telnetlib", "websocket", "websockets", "asyncio"}
LISTENERS = {"HTTPServer", "ThreadingHTTPServer", "TCPServer", "ThreadingTCPServer", "UDPServer"}


def rel(path: Path) -> str:
    return path.relative_to(PACKAGE).as_posix()


def imports(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.module
            for alias in node.names:
                yield f"{node.module}.{alias.name}"


def hits(name: str, banned: set[str]) -> bool:
    return any(name == b or name.startswith(b + ".") for b in banned)


def mints_consent(tree) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
            if name in ("Consent", "preview"):
                return True
    return False


def listens(tree) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in LISTENERS:
            return True
        if isinstance(node, ast.Attribute) and node.attr in LISTENERS:
            return True
    return False


def calls(tree):
    """Bare builtins as `name`, os functions as `os.name`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                yield f.id
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "os":
                yield "os." + f.attr


@pytest.mark.parametrize("path", FILES, ids=rel)
def test_boundaries(path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    name = rel(path)
    names = list(imports(tree))
    called = set(calls(tree))
    problems = []
    if name == INGRESS:
        problems += [n for n in names if hits(n, OUTBOUND)]
    elif name != "core/egress.py":
        problems += [n for n in names if hits(n, NETWORK)]
    if name != INGRESS and listens(tree):
        problems.append("socket server created outside core/ingress.py")
    if name != "core/procenv.py":
        problems += [n for n in names if hits(n, PROCESS_MODULES)]
        problems += [f"{c}()" for c in called & {"os." + c for c in PROCESS_CALLS}]
        problems += [n for n in names if n in {f"os.{c}" for c in PROCESS_CALLS}]
    problems += [n for n in names if hits(n, DYNAMIC_MODULES)]
    if name != "core/procenv.py":
        problems += [n for n in names if hits(n, {"ctypes"})]
    problems += [f"{c}()" for c in called & DYNAMIC_CALLS]
    if name.startswith("core/") or path.name == "logic.py":
        problems += [n for n in names if hits(n, {"bpy", "bmesh", "mathutils", "gpu"})]
    literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    for feature, owners in STANDING_FEATURES.items():
        if feature in literals and name not in owners:
            problems.append(f"standing feature {feature!r} used outside {sorted(owners)}")
    if mints_consent(tree) and name not in CONSENT_SITES and not name.startswith("ui/"):
        problems.append("egress consent minted outside CONSENT_SITES")
    assert not problems, f"{name}: {sorted(set(problems))}"


def test_gate_sees_files():
    assert any(rel(p) == "core/egress.py" for p in FILES)

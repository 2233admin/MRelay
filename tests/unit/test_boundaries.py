import ast
import json
import sys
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
STANDING_FEATURES = {
    "llm.chat": {"generation/llm.py", "blender/prefs.py"},
    "notify.webhook": {"notify/ops.py", "blender/prefs.py"},
}
CONSENT_SITES = {"core/egress.py", "generation/cloud.py", "generation/ops.py"}
# The only file allowed to listen on a socket. It may import server modules, never client ones.
INGRESS = "core/ingress.py"
OUTBOUND = {"urllib", "ssl", "socket", "requests", "urllib3", "httpx", "aiohttp", "ftplib"}
OUTBOUND |= {"smtplib", "telnetlib", "websocket", "websockets", "asyncio"}
LISTENERS = {"HTTPServer", "ThreadingHTTPServer", "TCPServer", "ThreadingTCPServer", "UDPServer"}
# The only file allowed to load a native module, after checking it against bin/SHA256SUMS.
NATIVE_LOADER = "agent/rust_host.py"
# http.client is the one client library the three owners below may import; everything else stays out.
PROXY = "agent/mcp_proxy.py"
HTTP_CLIENT_OWNERS = {"core/egress.py", "core/ingress.py", PROXY}
CONNECTORS = {"HTTPConnection", "HTTPSConnection", "create_connection", "urlopen"}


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


def used_names(tree) -> set[str]:
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            out.add(node.id)
        elif isinstance(node, ast.Attribute):
            out.add(node.attr)
    return out


def calls(tree):
    """Bare builtins as `name`, os functions as `os.name`."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                yield f.id
            elif isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id == "os":
                yield "os." + f.attr


VENDORED = "infheart/"
BASELINE = Path(__file__).with_name("boundary_baseline.json")
REQUESTS_GATE = "core/requests_gate/"


def violations(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    name = rel(path)
    names = list(imports(tree))
    called = set(calls(tree))
    problems = []
    if name == INGRESS:
        problems += [n for n in names if hits(n, OUTBOUND)]
        problems += [f"{u}()" for u in used_names(tree) & CONNECTORS]
    elif name == PROXY:
        problems += [n for n in names if hits(n, NETWORK) and not hits(n, {"http.client"})]
    elif name != "core/egress.py" and not name.startswith(REQUESTS_GATE):
        problems += [n for n in names if hits(n, NETWORK)]
    if name != INGRESS and listens(tree):
        problems.append("socket server created outside core/ingress.py")
    if name != "core/procenv.py":
        problems += [n for n in names if hits(n, PROCESS_MODULES)]
        problems += [f"{c}()" for c in called & {"os." + c for c in PROCESS_CALLS}]
        problems += [n for n in names if n in {f"os.{c}" for c in PROCESS_CALLS}]
    dynamic = [n for n in names if hits(n, DYNAMIC_MODULES)]
    problems += [n for n in dynamic if name != NATIVE_LOADER or n != "importlib.util"]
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
    return sorted(set(problems))


OWN_FILES = [p for p in FILES if not rel(p).startswith(VENDORED)]
VENDORED_FILES = [p for p in FILES if rel(p).startswith(VENDORED)]


@pytest.mark.parametrize("path", OWN_FILES, ids=rel)
def test_boundaries(path):
    problems = violations(path)
    assert not problems, f"{rel(path)}: {problems}"


def test_vendored_violations_only_shrink():
    """Ported original code may keep the violations recorded in the baseline, never new ones.

    When a violation is removed, delete it from boundary_baseline.json too, so the baseline only shrinks."""
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
    current = {rel(p): v for p in VENDORED_FILES if (v := violations(p))}
    new = {f: sorted(set(v) - set(baseline.get(f, []))) for f, v in current.items()}
    new = {f: v for f, v in new.items() if v}
    assert not new, f"new violations in ported code: {new}"
    stale = {f: sorted(set(v) - set(current.get(f, []))) for f, v in baseline.items()}
    stale = {f: v for f, v in stale.items() if v}
    assert not stale, f"fixed violations still listed in the baseline, remove them: {stale}"


def test_gate_sees_files():
    assert any(rel(p) == "core/egress.py" for p in FILES)


def test_only_owners_import_http_client():
    for path in OWN_FILES:
        names = list(imports(ast.parse(path.read_text(encoding="utf-8"))))
        if hits_any := [n for n in names if hits(n, {"http.client"})]:
            assert rel(path) in HTTP_CLIENT_OWNERS, (rel(path), hits_any)


def test_proxy_is_standalone_stdlib_and_loopback_only():
    path = PACKAGE / PROXY
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0, "no relative imports: the proxy runs as a plain script"
    for name in imports(tree):
        assert name.split(".")[0] in sys.stdlib_module_names, name
    # the only HTTP connection the proxy opens is to the literal loopback address
    targets = [
        node.args[0].value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "attr", "") == "HTTPConnection"
        and node.args
        and isinstance(node.args[0], ast.Constant)
    ]
    assert targets == ["127.0.0.1"], targets
    text = path.read_text(encoding="utf-8")
    assert "non-loopback" in text and 'parts.hostname != "127.0.0.1"' in text


def test_ingress_has_no_connect_calls():
    tree = ast.parse((PACKAGE / INGRESS).read_text(encoding="utf-8"))
    assert not (used_names(tree) & CONNECTORS)

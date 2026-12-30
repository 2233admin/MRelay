# SPDX-License-Identifier: GPL-3.0-only
"""The Rust channel (rust/): its bridge runs inside Blender and calls MRelay's operations in-process.

An agent starts `bin/<platform>/rust-blender-mcp` and either reaches the Blender that is open or launches one
without a window; that one loads the bridge itself and calls `attach` through sys._mrelay_attach. If the agent
launches one with a window to be watched (preview), MRelay serves from `register` and keeps its panels closed.
"""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path

import bpy

from ..blender import prefs
from ..core.ingress import Gateway, Scope
from ..core.ops import REGISTRY
from ..stage import pointer
from .observe import ops as observe_ops

BIN = Path(__file__).resolve().parents[1] / "bin"
SKILLS = Path(__file__).resolve().parent / "skills" / "bundled"
_bridge = None
_launched = False  # this Blender belongs to the agent that started it
_preview = False  # it has a window, for the user to watch


def folder() -> Path:
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    return BIN / f"{system}-{arch}"


def components() -> tuple[Path, Path]:
    """(server, bridge) for this platform, checked against bin/SHA256SUMS."""
    here = folder()
    windows = sys.platform == "win32"
    server = here / ("rust-blender-mcp.exe" if windows else "rust-blender-mcp")
    bridge = here / ("bmcp_bridge.pyd" if windows else "bmcp_bridge.so")
    sums = BIN / "SHA256SUMS"
    known = dict(reversed(line.split()) for line in sums.read_text().splitlines()) if sums.is_file() else {}
    for path in (server, bridge):
        if not path.is_file():
            raise ValueError(f"没有 {here.name} 的 Rust 组件，运行 python tools/build_rust.py 编译")
        if hashlib.sha256(path.read_bytes()).hexdigest() != known.get(f"{here.name}/{path.name}"):
            raise ValueError(f"Rust 组件校验失败：{path.name}")
    if not os.access(server, os.X_OK):
        server.chmod(0o755)  # archives drop the flag
    return server, bridge


def available() -> bool:
    try:
        components()
    except (OSError, ValueError):
        return False
    return True


def client_config(project: Path) -> dict:
    server, _ = components()
    return {"command": str(server), "args": [], "env": {"MRELAY_PROJECT": str(project)}}


def _tier() -> str:
    return "自动执行" if _launched else prefs.permission_tier()


def _call(name: str | None, arguments: str, query: str | None, read_only: bool):
    def scope() -> Scope:
        tier = "需确认" if read_only else _tier()
        return Scope(bpy.context, tier, bool(bpy.context.scene.get(observe_ops.SANDBOX)))

    def execute(fn):
        scene = observe_ops.agent_scene(bpy.context.scene)
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            scene.view_layers[0].update()
            return fn()

    gateway = Gateway(
        registry=REGISTRY, root=prefs.project_root(), scope=scope, executor=execute, skills_root=SKILLS
    )
    if not name:
        reply = gateway._find(query or "")
    elif name not in {op.id for op in REGISTRY.all()}:
        return False, f"没有 {name}，先用 query 查找", False, []
    else:
        reply = gateway._call({"name": name, "arguments": json.loads(arguments)})
    ok = not reply["isError"]
    text = "\n".join(c["text"] for c in reply["content"] if c["type"] == "text")
    images = [(c["mimeType"], base64.b64decode(c["data"])) for c in reply["content"] if c["type"] == "image"]
    changed = ok and bool(name) and REGISTRY.get(name).effect != "readonly"
    if changed and _preview and not bpy.app.timers.is_registered(pointer.follow):
        bpy.app.timers.register(pointer.follow, first_interval=0.05)
    return ok, text, changed, images


def refresh() -> None:
    """Rust's own editing tools follow the permission tier too; Python execution stays off."""
    if _bridge is not None:
        _bridge.limit(_tier() == "需确认", "off")


def attach(bridge, launched: bool = True) -> None:
    global _bridge, _launched
    _bridge, _launched = bridge, launched
    chosen = os.environ.get("MRELAY_PROJECT") if launched else None
    if chosen:
        prefs.session_root = Path(chosen).expanduser().resolve()
        prefs.session_root.mkdir(parents=True, exist_ok=True)
    bridge.set_host(_call)
    refresh()


def load():
    """The bridge as a module, not serving: for what it computes."""
    module = sys.modules.get("bmcp_bridge")
    if module is None:
        _, path = components()
        spec = importlib.util.spec_from_file_location("bmcp_bridge", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules["bmcp_bridge"] = module
    return module


def start(headless: bool = False, launched: bool = False):
    """Load the bridge into this Blender and serve. Returns the module."""
    if _bridge is not None:
        return _bridge
    module = load()
    attach(module, launched=launched)
    module.start(headless=headless)
    return module


def stop() -> None:
    global _bridge
    module, _bridge = _bridge, None
    sys.modules.pop(f"{__name__}.bmcp_bridge", None)
    if module is not None:
        module.stop()
        module.set_host(None)


def _open_preview() -> None:
    global _preview
    module = start(launched=True)
    sys.modules[f"{__name__}.bmcp_bridge"] = module  # tells the launching server not to bring its own
    studio = sys.modules.get(__package__.rsplit(".", 1)[0] + ".infheart.native.production.studio")
    if studio and bpy.app.timers.is_registered(studio._open_studio):
        bpy.app.timers.unregister(studio._open_studio)
    pointer.prepare(clay=True)
    _preview = True


def register() -> None:
    sys._mrelay_attach = attach
    prefs.tier_listeners.append(refresh)
    # Only a Blender started by rust-blender-mcp inherits this variable.
    if os.environ.get("MRELAY_PROJECT") and not bpy.app.background and available():
        _open_preview()


def unregister() -> None:
    stop()
    if refresh in prefs.tier_listeners:
        prefs.tier_listeners.remove(refresh)
    if getattr(sys, "_mrelay_attach", None) is attach:
        del sys._mrelay_attach

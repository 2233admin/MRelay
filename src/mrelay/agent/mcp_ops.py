# SPDX-License-Identifier: GPL-3.0-only
"""Runs the MCP service inside Blender: tool calls hop to the main thread through bpy.app.timers."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import bpy

from ..blender import prefs
from ..core.ingress import Gateway, Ingress, Scope
from ..core.ops import REGISTRY, Operation, Result
from . import rust_host
from .observe import ops as observe_ops

SKILLS = Path(__file__).resolve().parent / "skills" / "bundled"
CORE = (
    "builtin.find", "builtin.describe", "builtin.run", "character.base", "character.reference",
    "character.compare", "model.subdiv_check", "model.gate", "scene.context", "observe.objects",
    "observe.object_detail", "observe.render", "lighting.three_point", "shots.create_shot",
    "checkpoint.create", "delivery.usd_export", "delivery.exchange_export",
)  # fmt: skip
DRAIN_INTERVAL = 0.01
CALL_TIMEOUT = 120.0


class _Job:
    def __init__(self, fn: Callable[[], Any]):
        self.fn = fn
        self.done = threading.Event()
        self.value: Any = None
        self.error: BaseException | None = None

    def run(self) -> None:
        try:
            self.value = self.fn()
        except BaseException as error:  # handed back to the waiting thread
            self.error = error
        finally:
            self.done.set()


class MainThreadRunner:
    """Callable executor: queues a job for the main thread and waits for it, up to CALL_TIMEOUT."""

    def __init__(self):
        self._jobs: queue.Queue[_Job] = queue.Queue()
        self._lock = threading.Lock()
        self._armed = False

    def __call__(self, fn: Callable[[], Any], timeout: float = CALL_TIMEOUT) -> Any:
        job = _Job(fn)
        self._jobs.put(job)
        self._arm()
        if not job.done.wait(timeout):
            raise TimeoutError("main thread did not run the job in time")
        if job.error is not None:
            raise job.error
        return job.value

    def _arm(self) -> None:
        with self._lock:
            if not self._armed:
                self._armed = True
                bpy.app.timers.register(self.drain, first_interval=0.0)

    def drain(self) -> float | None:
        """Timer callback on the main thread. Returns None (stop) when nothing is pending."""
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                break
            job.run()
        with self._lock:
            if self._jobs.empty():
                self._armed = False
                return None
        return DRAIN_INTERVAL

    def rest(self) -> None:
        """Stop the timer; what is still waiting, from the MCP service or a page, is told so and not run."""
        if bpy.app.timers.is_registered(self.drain):
            bpy.app.timers.unregister(self.drain)
        while True:
            try:
                job = self._jobs.get_nowait()
            except queue.Empty:
                break
            job.error = RuntimeError("the service was stopped")
            job.done.set()
        with self._lock:
            self._armed = False


_runner = MainThreadRunner()
_ingress: Ingress | None = None
presenter = None  # set by tools/headless.py --show


def on_main(fn: Callable[[], Any]) -> Any:
    """Run on the main thread, in the active sandbox when one is open, with Blender's full context."""

    def run():
        scene = observe_ops.agent_scene(bpy.context.scene)
        with bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0]):
            scene.view_layers[0].update()  # objects linked by the previous call are not listed until then
            return fn()

    return _runner(run)


def scope() -> Scope:
    """Called inside on_main, so the context already points at the agent's scene."""
    scene = bpy.context.scene
    return Scope(
        context=bpy.context,
        tier=prefs.permission_tier(),
        sandboxed=bool(scene.get(observe_ops.SANDBOX)),
    )


def status() -> dict[str, Any]:
    running = _ingress is not None and _ingress.running
    return {"running": running, "url": _ingress.url if running else ""}


def shutdown() -> None:
    global _ingress
    if _ingress is not None:
        _ingress.stop()
        _ingress = None
    rust_host.stop()
    _runner.rest()


def _start(ctx, v):
    global _ingress
    settings = prefs.get()
    if not settings.mcp_enabled:
        raise ValueError("未在偏好设置中启用本机 MCP 服务")
    if status()["running"]:
        raise ValueError("MCP 服务已在运行")
    root = prefs.project_root()
    gateway = Gateway(
        registry=REGISTRY,
        root=root,
        scope=scope,
        executor=on_main,
        skills_root=SKILLS,
        core=CORE,
        presenter=presenter,
    )
    _ingress = Ingress(gateway)
    url = _ingress.start(port=settings.mcp_port)
    rust = rust_host.available()
    if rust:
        rust_host.start(headless=bpy.app.background)
    return Result(True, "MCP 服务已启动" + ("（Rust）" if rust else f"：{url}"), {"url": url, "rust": rust})


def _stop(ctx, v):
    if not status()["running"]:
        return Result(True, "MCP 服务未在运行")
    shutdown()
    return Result(True, "MCP 服务已停止")


REGISTRY.add(
    Operation(
        id="mcp.start",
        label="启动 MCP 服务",
        description="在本机 127.0.0.1 启动 MCP 服务（需先在偏好设置中启用）",
        params=(),
        run=_start,
        undo=False,
        agent=False,
    )
)
REGISTRY.add(
    Operation(
        id="mcp.stop",
        label="停止 MCP 服务",
        description="停止本机 MCP 服务并删除连接描述文件",
        params=(),
        run=_stop,
        undo=False,
        agent=False,
    )
)

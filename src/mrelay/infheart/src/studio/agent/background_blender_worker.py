"""Background Blender process that runs one Agent build script per stdin line; no add-on registration.

Each job starts from ``read_factory_settings(use_empty=True)``, runs the script in a namespace with ``bpy`` and
``mathutils``, and keeps what the script built in a collection named ``Build``. The result is one compressed
``result.blend`` with every image packed, plus the world bounds of the build in metres, so the session can
append and place it. Progress is read from the script's own ``PROGRESS i/n note`` prints (or a ``PROGRESS(...)``
call) and forwarded as ``IHO-BUILD PROGRESS`` lines; stdout that is not protocol goes to the process's log.
"""

from __future__ import annotations

import io
import json
import math
import re
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

import bpy
import mathutils
from mathutils import Euler, Matrix, Quaternion, Vector

if TYPE_CHECKING:
    from bpy.types import Collection

PROTOCOL = "IHO-BUILD "
VERSION = 1
BUILD_COLLECTION = "Build"
_SCRIPT_NAME = "<background build>"
_PROGRESS_LINE = re.compile(r"^\s*PROGRESS\s+(\d+)\s*/\s*(\d+)\s*(.*)$")
_REAL = sys.stdout
# The job whose script runs now: its id tags every progress line so a stale one is ignored.
_JOB_ID = ""
# 心跳: while a script runs, a thread says HEARTBEAT this often. A script holding the interpreter in a long C call
# silences it; the pool then reads the process's CPU time to tell a busy build from a hung one.
HEARTBEAT_SECONDS = 2.0
_EMIT_LOCK = threading.Lock()
_RUNNING = threading.Event()


def emit(kind: str, payload: dict) -> None:
    """One protocol line for the pool. A broken pipe ends the process (the pool is gone)."""
    with _EMIT_LOCK:
        _REAL.write(PROTOCOL + kind + " " + json.dumps(payload, ensure_ascii=False) + "\n")
        _REAL.flush()


def _heartbeat() -> None:
    while True:
        time.sleep(HEARTBEAT_SECONDS)
        if _RUNNING.is_set():
            try:
                emit("HEARTBEAT", {"id": _JOB_ID})
            except (OSError, ValueError):  # The pool is gone; the main loop ends with stdin.
                return


def progress(current: int, total: int, note: str = "") -> None:
    """What a build script calls (or prints as ``PROGRESS i/n note``) to show where it is."""
    emit("PROGRESS", {"id": _JOB_ID, "current": int(current), "total": max(1, int(total)), "note": str(note)})


class _ProgressFilter(io.TextIOWrapper):
    """``sys.stdout`` for the build script: ``PROGRESS i/n note`` prints become protocol, the rest is log."""

    def __init__(self, target: TextIO) -> None:
        # TextIOWrapper needs a buffer; this filter only overrides the text surface.
        super().__init__(io.BytesIO(), encoding="utf-8", errors="replace", write_through=True)
        object.__setattr__(self, "_target", target)
        object.__setattr__(self, "_pending", "")

    def write(self, text: str) -> int:
        pending = self._pending + text
        lines = pending.split("\n")
        object.__setattr__(self, "_pending", lines.pop())
        for line in lines:
            self._line(line)
        return len(text)

    def flush(self) -> None:
        if self._pending:
            self._line(self._pending)
            object.__setattr__(self, "_pending", "")
        self._target.flush()

    def _line(self, line: str) -> None:
        match = _PROGRESS_LINE.match(line)
        if match:
            progress(int(match.group(1)), int(match.group(2)), match.group(3).strip())
        elif line.strip():
            with _EMIT_LOCK:  # Never inside a heartbeat line.
                self._target.write(line + "\n")
                self._target.flush()

    def isatty(self) -> bool:
        return False

    def fileno(self) -> int:
        return self._target.fileno()


def reset() -> Collection:
    """An empty file whose active collection is ``Build``: what a build script starts from."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    collection = bpy.data.collections.new(BUILD_COLLECTION)
    bpy.context.scene.collection.children.link(collection)
    layer = bpy.context.view_layer.layer_collection.children[BUILD_COLLECTION]
    bpy.context.view_layer.active_layer_collection = layer
    return collection


def _unparent(collection: Collection) -> None:
    """A script may parent to something it also made outside Build; the Build keeps its own objects whole."""
    members = set(collection.all_objects)
    for obj in members:
        if obj.parent is not None and obj.parent not in members:
            world = obj.matrix_world.copy()
            obj.parent = None
            obj.matrix_world = world


def _prune(collection: Collection) -> None:
    """Objects the script left outside Build stay out of the file unless a Build object uses them (a modifier,
    constraint or parent target): a scene slot imports every object the file holds."""
    members = set(collection.all_objects)
    extra = [obj for obj in bpy.data.objects if obj not in members]
    if not extra:
        return
    users = bpy.data.user_map(subset=extra)
    loose = [obj for obj in extra
             if all(isinstance(user, (bpy.types.Collection, bpy.types.Scene)) for user in users.get(obj, ()))]
    if loose:
        bpy.data.batch_remove(loose)


def _bounds(collection: Collection, scale: float) -> list[list[float]] | None:
    """World bounds of the build's meshes in metres, modifiers included; None without mesh vertices."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    low = [math.inf, math.inf, math.inf]
    high = [-math.inf, -math.inf, -math.inf]
    measured = False
    for obj in collection.all_objects:
        if obj.type != "MESH":
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            matrix = evaluated.matrix_world
            for vertex in mesh.vertices:
                point = matrix @ vertex.co
                for axis in range(3):
                    low[axis] = min(low[axis], point[axis])
                    high[axis] = max(high[axis], point[axis])
                measured = True
        finally:
            evaluated.to_mesh_clear()
    if not measured:
        return None
    return [[value * scale for value in low], [value * scale for value in high]]


def _pack(warnings: list[str]) -> None:
    for image in bpy.data.images:
        if image.source != "FILE" or image.packed_file is not None:
            continue
        try:
            image.pack()
        except RuntimeError as error:
            warnings.append(f"{image.name}: {error}")


def run(job: dict) -> dict:
    """One build: factory-empty file, the script, then the packed ``Build`` collection saved to ``path``."""
    global _JOB_ID
    _JOB_ID = str(job.get("id", ""))
    started = time.monotonic()
    script = str(job.get("script", ""))
    if not script.strip():
        raise ValueError("The build script is empty.")
    collection = reset()
    namespace = {
        "__name__": "__background_build__",
        "__file__": _SCRIPT_NAME,
        "bpy": bpy,
        "mathutils": mathutils,
        "math": math,
        "Matrix": Matrix,
        "Vector": Vector,
        "Euler": Euler,
        "Quaternion": Quaternion,
        "PROGRESS": progress,
    }
    exec(compile(script, _SCRIPT_NAME, "exec"), namespace)
    sys.stdout.flush()
    bpy.context.view_layer.update()
    _unparent(collection)
    bpy.context.view_layer.update()
    members = list(collection.all_objects)
    if not members:
        raise ValueError(f'The build script created no objects in the "{BUILD_COLLECTION}" collection.')
    _prune(collection)
    scale = float(bpy.context.scene.unit_settings.scale_length or 1.0)
    bounds = _bounds(collection, scale)
    warnings: list[str] = []
    _pack(warnings)
    path = Path(str(job["path"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True, copy=True, check_existing=False)
    return {"id": _JOB_ID, "path": str(path), "objects": len(members),
            "names": [obj.name for obj in members], "bounds_m": bounds, "unit_m": scale,
            "seconds": round(time.monotonic() - started, 3), "warnings": warnings}


def main() -> None:
    sys.stdout = _ProgressFilter(_REAL)
    threading.Thread(target=_heartbeat, name="iho-build-heartbeat", daemon=True).start()
    emit("READY", {"version": VERSION})
    for line in sys.stdin:
        if not line.strip():
            continue
        job: dict | None = None
        try:
            job = json.loads(line)
            if not isinstance(job, dict):
                continue
            _RUNNING.set()
            try:
                result = run(job)
            finally:
                _RUNNING.clear()
        except BaseException as error:  # A build script's own SystemExit included; the worker stays alive.
            emit("RESULT", {"id": str(job.get("id", "")) if isinstance(job, dict) else "",
                            "error": str(error) or type(error).__name__,
                            "traceback": traceback.format_exc()[-4000:], "reason": "failed"})
        else:
            emit("RESULT", result)


if __name__ == "__main__":
    main()

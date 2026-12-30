# SPDX-License-Identifier: GPL-3.0-only
"""Runs in its own Blender: solve the opened .blend and save it with the motion. Never imported.

blender dressed.blend --python solve_worker.py -- <solver folder> <CUDA | ROCM | CPU>
Order of the steps after debug/solve.py of ZOZO's Contact Solver, whose own commands do the work.
"""

import json
import os
import sys
import time
import traceback
from pathlib import Path

import bpy
import numpy as np
from bl_ext.user_default.ppf_contact_solver.mcp.decorators import get_handler_registry

sys.path.insert(0, str(Path(__file__).parent))
import logic
import rest

sys.path.pop(0)  # the other files here must not stand in for modules of the same name elsewhere

SOLVER, DEVICE = sys.argv[-2:]
BLEND = Path(bpy.data.filepath)
REPORT = BLEND.with_name("report.json")
IDLE = ("Ready to Run", "Resumable")
FAILED = ("Simulation Failed", "Error", "Protocol Version Mismatch")
beat = [0.0]
told = {"started": time.time(), "step": "open", "done": False, "error": ""}


def tell(**now):
    told.update(now, seconds=round(time.time() - told["started"], 1))
    beat[0] = time.time()
    REPORT.write_text(json.dumps(told, ensure_ascii=False, indent=1), encoding="utf-8")


def call(name, **arguments):
    reply = get_handler_registry()[name]["func"](arguments)
    if reply.get("status") == "error":
        raise RuntimeError(f"{name}: {reply.get('message')}")
    return reply


def remote():
    now = call("get_remote_status")
    why = (
        now.get("start_refusal") or now.get("prepare_refusal") or now.get("server_error") or now.get("error")
    )
    if now.get("violations"):
        why = f"{why or 'refused'}: {json.dumps(now['violations'])[:1500]}"
    if why or now["current_status"] in FAILED:
        raise RuntimeError(why or now["current_status"])
    return now


def linked(key):
    now = call("get_connection_info")["connection_status"]
    if now["error"]:
        raise RuntimeError(now["error"])
    return bool(now[key])


class Watch:
    """Reads the points the solver writes for every frame, so that it can be stopped once the cloth rests."""

    def __init__(self, project, fps, after):
        self.project, self.fps, self.after = project, fps, after
        self.folder, self.next, self.last, self.moved, self.now = None, after, None, [], {}

    def look(self, frame):
        if self.folder is None:
            found = Path(SOLVER).glob(f"local/share/ppf-cts/*/{self.project}/session/output")
            self.folder = next(iter(found), None)
        while self.folder and self.next < frame:  # the newest one may still be being written
            path = self.folder / f"vert_{self.next}.bin"
            if not path.is_file():
                break
            points = np.fromfile(path, "<f4").reshape(-1, 3)
            if self.last is not None and len(self.last) == len(points):
                self.moved += rest.steps([self.last, points])
                self.now = rest.state(self.moved, self.fps)
            self.last, self.next = points, self.next + 1
            if self.now.get("settled"):
                break
        return self.now


def steps():
    """Yields while it waits; the timer below comes back."""
    yield 2.0  # the add-on's own start-up timers
    tell(step="settings")
    project = f"mrelay-{int(time.time())}"
    call("set_scene_parameters", project_name=project)
    scene = call("get_scene_parameters")
    given = scene["parameters"]
    frames, fps = given["frame_count"], given["frame_rate"]
    # nothing falls before the seams are sewn, and it takes a moment to get going
    watch = Watch(project, fps, given.get("sew_first_frames", 0) + round(fps / 2))
    call("set_current_frame", frame=scene["effective_start_frame"])
    tell(step="connect", frames=frames)
    how = {"device": "CPU"} if DEVICE == "CPU" else {"device": "GPU", "gpu_backend": DEVICE}
    where = "connect_win_native" if sys.platform == "win32" else "connect_linux_native"
    call(where, path=SOLVER, port=20000 + os.getpid() % 20000, **how)
    while not linked("connected"):
        yield 0.3
    if not linked("server_running"):
        call("start_remote_server")
        while not linked("server_running"):
            yield 0.3
    tell(step="transfer")
    call("transfer_data")
    while True:
        yield 0.3
        now = remote()
        if now["current_status"] in IDLE and not now["frames_arriving"]:
            break
    tell(step="solve")
    call("run_simulation")
    short, stopped = None, False
    while True:
        yield 0.5
        now = remote()
        frame = (now.get("server_response") or {}).get("frame")
        tell(frame=frame)
        if frame is not None and not stopped:
            tell(rest=watch.look(int(frame)))
            if watch.now.get("settled") and int(frame) < frames - 1 and now["current_status"] not in IDLE:
                call("terminate_simulation")
                stopped = True
        if now["current_status"] not in IDLE or now["frames_arriving"] or frame is None:
            short = None
        elif stopped or int(frame) >= frames - 1:
            break
        else:
            short = short or time.time()
            if time.time() - short > 30:
                raise RuntimeError(f"解算停在第 {frame} 帧，共 {frames - 1} 帧")
    tell(step="fetch")
    call("fetch_animation")
    while True:
        yield 0.5
        now = call("get_fetch_status")
        tell(fetched=now["fetched_count"])
        last = now.get("last_fetch") or {}
        if now["frames_arriving"] or not last:
            continue
        if last.get("level") != "INFO" or now["unfetched_count"]:
            raise RuntimeError(last.get("message") or "没有取回全部帧")
        break
    tell(step="save")
    shown = scene["effective_start_frame"] + max(now["fetched_count"], 1)
    bpy.context.scene.frame_end = shown
    bpy.context.scene.frame_set(shown)
    bpy.ops.wm.save_as_mainfile(filepath=str(BLEND.with_name("solved.blend")))
    tell(done=True, step="done")


def closing():
    """The solver is a program of its own: it has to be gone before this Blender is."""
    try:
        call("stop_remote_server")
        for _ in range(60):
            if not call("get_connection_info")["connection_status"]["server_running"]:
                break
            yield 0.5
    except Exception as error:
        print("solver not stopped:", error)
    bpy.ops.wm.quit_blender()


work = steps()


def turn():
    try:
        wait = next(work)
        if time.time() - beat[0] > logic.BEAT:
            tell()
        return wait
    except StopIteration:
        pass
    except Exception as error:
        try:
            tell(error=f"{type(error).__name__}: {error}", trace=traceback.format_exc()[-1500:])
        except OSError as unwritten:  # a full disk must not keep the solver running
            print("report not written:", unwritten)
    end = closing()
    bpy.app.timers.register(lambda: next(end, None), first_interval=0.5)
    return None


tell()
bpy.app.timers.register(turn, first_interval=1.0)

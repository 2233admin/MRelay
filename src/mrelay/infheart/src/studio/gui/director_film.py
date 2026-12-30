"""一键成片: films the whole-task replay as 大师运镜 directs it and saves an MP4.

Nothing is filmed while the Agent works. After a run, the end bar offers "Save replay" (with ``director_record`` set to
16:9 or 9:16) and the finish ceremony calls ``save_from_replay``: the replay (``component/demo_replay.py``) plays the
task in its temporary scene at 1x, or at 4x with ``director_timelapse`` (延时摄影), the director moves the view through
it, and the Studio's TIMER renders the host 3D view into a ``GPUOffScreen`` about 15 times a second (same view as the
viewport, the film's own aspect, no overlays or gizmos, no Studio windows), reads the pixels and hands them to a
``FilmWriter`` thread. The take ends a few seconds into the closing reveal (the replay then closes), on "Save replay" or
at ten minutes; closing the replay first cancels it. The writer encodes in the background and the end bar offers
"Open film".

Rendering runs on the modal TIMER only: on Blender 5.2+ a ``draw_view3d`` nested in the POST_PIXEL draw deadlocks
the next native frame. Nothing is written anywhere unless the user asked for a film.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import shutil
import tempfile
import threading
from time import monotonic, perf_counter
from typing import TYPE_CHECKING

import bpy
import gpu
from mathutils import Matrix
import numpy as np

from . import preview_video_still
from .camera_director import LETTERBOX
from .director_film_core import (FINAL_HOLD, JPEG_QUALITY, MAX_SECONDS, FilmClock, FilmWriter, FramePacer,
                                 PipeEncoder, SequenceEncoder, film_action, film_name, film_orientation,
                                 film_projection, film_size, films_folder, find_ffmpeg, play, replay_speed,
                                 unique_path, write_png)
from .preview_view import Setting, _borrowed, borrow_view
from .scene_focus import _host_context, _safe_area, _view
from ..agent.visibility.journal import JOURNAL, SCENE_KINDS
from ..assets.paths import app_data_dir, app_temp_dir
from ..component.director_overlay import EndAction
from ...i18n import _T
from ...i18n.translations.camera_director import CONTEXT as DIRECTOR_TCTX
from ...logger import logger
from ...utils import get_pref

try:
    from ....image_io import oiio
except ImportError:  # Blender builds without the binding: PNG frames instead of JPEG
    oiio = None

if TYPE_CHECKING:
    from bpy.types import Context, SpaceView3D

    from .camera_director import CameraDirector
    from ..component.demo_replay import TaskReplay
    from ..panels.app import AIStudio

# The film shows the scene, not the editor: overlays and gizmos off for the capture only.
CLEAN: tuple[Setting, ...] = (("overlay", "show_overlays", False), ("space", "show_gizmo", False))
# Engines whose viewport draws offscreen; anything else in Rendered (Cycles, a third-party engine) is filmed in
# Material Preview with the scene's world and lights from a private view, so the user's own render never restarts.
OFFSCREEN_ENGINES = frozenset({"BLENDER_EEVEE", "BLENDER_EEVEE_NEXT", "BLENDER_WORKBENCH"})
SUBFOLDER = "director_film"
# The replay has this long to open its scene before the film gives up.
OPEN_SECONDS = 10.


def _write_jpeg(frame: np.ndarray, path: Path) -> None:
    """A bottom-up RGBA frame as a top-down JPEG (writer thread)."""
    height, width = frame.shape[:2]
    rgb = np.ascontiguousarray(frame[::-1, :, :3])
    spec = oiio.ImageSpec(width, height, 3, oiio.UINT8)
    spec.attribute("Compression", f"jpeg:{JPEG_QUALITY}")
    output = oiio.ImageOutput.create(str(path))
    if output is None:
        raise OSError(f"No JPEG writer: {oiio.geterror()}")
    try:
        if not output.open(str(path), spec) or not output.write_image(rgb):
            raise OSError(output.geterror())
    finally:
        output.close()


@dataclass
class _Take:
    mode: str
    size: tuple[int, int]
    writer: FilmWriter
    clock: FilmClock
    pacer: FramePacer
    final_since: float = 0.
    frames: int = 0


@dataclass
class _Job:
    """A film being made from a session's replay."""

    session_id: str
    mode: str
    speed: float
    asked: float
    ended_at: float = 0.


class DirectorFilm:
    """Films the replay; ``tick`` from the Studio's TIMER, the end bar's button from the overlay."""

    def __init__(self, app: AIStudio, *, output_dir: Path | None = None, temp_root: Path | None = None,
                 ffmpeg: str | None = None, blender: str | None = None) -> None:
        self.app = app
        self._output_dir = output_dir
        self._temp_root = temp_root
        self._ffmpeg = ffmpeg
        self._blender = blender
        self._closed = False
        self._take: _Take | None = None
        self._job: _Job | None = None
        # The last take's writer once capturing stopped: finishing, then done or failed.
        self._film: FilmWriter | None = None
        # Whose replay the take films, and the saved video of each session (the settlement page shows it).
        self._take_session = ""
        self._film_session = ""
        self._saved: dict[str, Path] = {}
        self._announced = True
        self._capped = False
        self._stop_requested = False
        self._offscreen: gpu.types.GPUOffScreen | None = None
        self.debug: dict = {}
        overlay = app.__dict__.get("director_overlay") if app is not None else None
        if overlay is not None:
            overlay.end_actions.append(self.end_actions)

    # State ------------------------------------------------------------------------------------------------------
    @property
    def recording(self) -> bool:
        return self._take is not None

    @property
    def busy(self) -> bool:
        """A film is being made or encoded."""
        film = self._film
        return self._job is not None or (film is not None and film.snapshot()[0] in {"recording", "finishing"})

    def _mode(self) -> str:
        try:
            return str(get_pref().director_record)
        except Exception:  # noqa: BLE001 - no add-on preferences (unregistered): offer nothing
            return "OFF"

    def _timelapse(self) -> bool:
        try:
            return bool(get_pref().director_timelapse)
        except Exception:  # noqa: BLE001 - no add-on preferences
            return False

    def _replay(self) -> TaskReplay | None:
        presence = self.app.__dict__.get("agent_presence") if self.app is not None else None
        return presence.replay if presence is not None else None

    # Making a film ----------------------------------------------------------------------------------------------
    def save_from_replay(self, session_id: str, orientation: str | None = None) -> bool:
        """Film the session's latest task from its replay, with camera work, and save it; False when it cannot start
        (the user is told why). ``orientation`` ("LANDSCAPE" / "PORTRAIT") overrides the ``director_record`` shape."""
        if self._closed or not session_id:
            return False
        if self.busy:
            self.app.push_info_message(_T("A film is already being made", DIRECTOR_TCTX))
            return False
        replay = self._replay()
        if replay is None:
            return False
        if replay.active:
            if replay.session_id != session_id:
                replay.close()
                self.app.push_info_message(_T("Close the replay first, then make the film", DIRECTOR_TCTX))
                return False
            # Already replaying this task: film it from its start.
            replay.seek(0)
        else:
            reason = replay.start(session_id)
            if reason:
                self.app.push_info_message(reason)
                return False
        mode = film_orientation(orientation, self._mode())
        replay.filming, replay.paused, replay.speed = True, False, replay_speed(self._timelapse())
        self._job = _Job(session_id, mode, replay.speed, monotonic())
        self._stop_requested = False
        logger.info("Director film from the replay of %s (%s, %gx)", session_id[:8], mode, replay.speed)
        return True

    def _cancel(self, message: str) -> None:
        """The replay closed before the film was done: nothing is saved."""
        job, self._job = self._job, None
        take, self._take = self._take, None
        if take is not None:
            take.writer.abort()
        self._free_target()
        if job is not None and message:
            self.app.push_info_message(message)
        logger.info("Director film cancelled")

    # Tick -------------------------------------------------------------------------------------------------------
    def tick(self, context: Context) -> None:
        if self._closed or threading.current_thread() is not threading.main_thread():
            return
        self._announce()
        job = self._job
        if job is None:
            return
        camera: CameraDirector | None = self.app.__dict__.get("camera_director")
        replay = self._replay()
        if camera is None or replay is None or not replay.active or replay.session_id != job.session_id:
            self._cancel(_T("Film cancelled", DIRECTOR_TCTX))
            return
        now = monotonic()
        if replay.applied < 0:
            if now - job.asked > OPEN_SECONDS:
                replay.close()
                self._cancel(_T("The film could not be saved", DIRECTOR_TCTX))
            return
        replay.filming, replay.speed = True, job.speed
        take = self._take
        if take is None:
            take = self._start(job.mode)
            if take is None:
                replay.filming = False
                self._job = None
                return
            self._take_session = job.session_id
        film_time = take.clock.update(now, True)
        if replay.ended:
            job.ended_at = job.ended_at or now
        if self._stop_requested or (job.ended_at and now - job.ended_at >= FINAL_HOLD) or film_time >= MAX_SECONDS:
            # Done: the closing reveal held a moment (or the user saved early, or the limit came).
            self._capped = film_time >= MAX_SECONDS
            self._end()
            self._job = None
            replay.close()
            return
        if not take.pacer.due(now):
            return
        started = perf_counter()
        try:
            frame = self._capture(context, take.size, camera)
        except (AttributeError, ReferenceError, RuntimeError, ValueError, TypeError, ZeroDivisionError):
            # A view that went away mid-take: skip the frame; the film holds the last one.
            logger.debug("Director film frame skipped", exc_info=True)
            frame = None
        cost = perf_counter() - started
        take.pacer.captured(monotonic(), cost)
        if frame is not None and take.writer.offer(film_time, frame):
            take.frames += 1
        self.debug = {"time": round(film_time, 2), "captured": take.frames, "dropped": take.writer.dropped,
                      "cost_ms": round(cost * 1000, 2), "speed": job.speed, "mode": job.mode}

    # Takes ------------------------------------------------------------------------------------------------------
    def _folder(self) -> Path:
        if self._output_dir is not None:
            return self._output_dir
        fallback = app_data_dir() / "films"
        try:
            folder = films_folder(str(get_pref().output_cache_dir), fallback)
        except Exception:  # noqa: BLE001 - no add-on preferences
            folder = fallback
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            # An output folder that cannot be written (a removed drive): the Studio's own data folder.
            folder = fallback
            folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _start(self, mode: str) -> _Take | None:
        size = film_size(mode)
        try:
            output = unique_path(self._folder(), film_name(datetime.now(), mode))
            writer = self._writer(size, output)
        except OSError:
            logger.exception("Director film could not start")
            self.app.push_error_message(_T("The film could not be saved", DIRECTOR_TCTX))
            return None
        self._film = None
        self._announced = True
        self._capped = False
        self._stop_requested = False
        self._take = _Take(mode, size, writer, FilmClock(), FramePacer())
        logger.info("Director film recording %s to %s", mode, output)
        return self._take

    def _writer(self, size: tuple[int, int], output: Path) -> FilmWriter:
        base = app_temp_dir(SUBFOLDER, temp_root=self._temp_root)
        base.mkdir(parents=True, exist_ok=True)
        work = Path(tempfile.mkdtemp(prefix="take-", dir=base))

        def cleanup() -> None:
            shutil.rmtree(work, ignore_errors=True)

        ffmpeg = find_ffmpeg() if self._ffmpeg is None else self._ffmpeg
        if ffmpeg:
            try:
                return FilmWriter(PipeEncoder(ffmpeg, size, output, work), cleanup=cleanup)
            except OSError:
                logger.warning("ffmpeg at %s did not start; Blender encodes the film instead", ffmpeg)
        blender = self._blender if self._blender is not None else bpy.app.binary_path
        save, extension = (_write_jpeg, ".jpg") if oiio is not None else (write_png, ".png")
        encoder = SequenceEncoder(work, size, output, blender, save=save, extension=extension)
        return FilmWriter(encoder, cleanup=cleanup)

    def _end(self) -> None:
        take, self._take = self._take, None
        self._stop_requested = False
        if take is None:
            return
        take.writer.finish(take.clock.time)
        self._film = take.writer
        self._film_session, self._take_session = self._take_session, ""
        self._announced = False
        self._free_target()
        logger.info("Director film take ended: %.1f s, %d frames captured, %d dropped", take.clock.time,
                    take.frames, take.writer.dropped)

    def save_now(self) -> None:
        """"Save replay" on the end bar: stop filming and save what is filmed; the next tick ends the take (the button
        runs inside the overlay's draw, where the offscreen is not freed)."""
        self._stop_requested = True

    @property
    def film_path(self) -> Path | None:
        """The last film once it is saved."""
        film = self._film
        if film is None:
            return None
        state, _progress, path, _error = film.snapshot()
        return path if state == "done" else None

    def film_for(self, session_id: str) -> tuple[str, Path | None, int | None]:
        """The session's replay video: ("making", None, percent or None) while it is filmed or encoded, ("done",
        path, None) once saved and still on disk, else ("none", None, None)."""
        job = self._job
        if session_id and job is not None and job.session_id == session_id:
            return "making", None, None
        film = self._film
        if session_id and film is not None and self._film_session == session_id:
            state, progress, _path, _error = film.snapshot()
            if state in {"recording", "finishing"}:
                return "making", None, None if progress is None else max(0, min(99, int(progress * 100)))
        path = self._saved.get(session_id)
        if path is not None and path.is_file():
            return "done", path, None
        return "none", None, None

    def open_film(self, path: Path | None = None) -> None:
        """Play the video in the system's player: ``path``, else the last saved one."""
        path = path or self.film_path
        if path is None or not path.is_file() or not play(path):
            self.app.push_warning_message(_T("The film file is no longer there", DIRECTOR_TCTX))

    def _announce(self) -> None:
        film = self._film
        if self._announced or film is None:
            return
        state, _progress, path, error = film.snapshot()
        if state == "done":
            self._announced = True
            if self._film_session and path is not None:
                self._saved[self._film_session] = path
            if self._capped:
                self.app.push_info_message(_T("The film stopped at its {minutes}-minute limit", DIRECTOR_TCTX)
                                           .format(minutes=int(MAX_SECONDS // 60)))
            self.app.push_success_message(_T("Film saved", DIRECTOR_TCTX))
            logger.info("Director film saved: %s", path)
        elif state == "failed":
            self._announced = True
            if error != "cancelled":
                self.app.push_error_message(_T("The film could not be saved", DIRECTOR_TCTX))
                logger.error("Director film failed: %s", error)

    # The end bar ------------------------------------------------------------------------------------------------
    def _offer_session(self) -> str:
        """The viewed conversation when its latest task can be replayed and nothing runs, else ""."""
        panel = self.app.__dict__.get("agent_panel")
        session = panel.current_session() if panel is not None else None
        if session is None or panel.service.any_running():
            return ""
        session_id = str(session.root_session_id or session.id or "")
        return session_id if any(step.kind in SCENE_KINDS for step in JOURNAL.steps(session_id)) else ""

    def end_actions(self) -> tuple[EndAction, ...]:
        writer = self._take.writer if self._take is not None else self._film
        if writer is not None:
            state, progress, _path, _error = writer.snapshot()
        elif self._job is None and self._mode() != "OFF":
            state, progress = "offer", None
        else:
            return ()
        action = film_action(state, progress)
        if action is None:
            return ()
        session_id = self._offer_session() if action.key == "film_make" else ""
        if action.key == "film_make" and not session_id:
            return ()
        label = _T(action.label, DIRECTOR_TCTX)
        if action.percent is not None:
            label = label.format(percent=action.percent)
        if action.key == "film_make":
            def run() -> None:
                self.save_from_replay(session_id)
        else:
            run = self.save_now if action.key == "film_save" else self.open_film
        tooltip = _T(action.tooltip, DIRECTOR_TCTX) if action.tooltip else ""
        return (EndAction(action.key, label, run, tooltip, action.enabled),)

    # Capture ----------------------------------------------------------------------------------------------------
    def _target(self, size: tuple[int, int]) -> gpu.types.GPUOffScreen:
        target = self._offscreen
        if target is None or (target.width, target.height) != size:
            self._free_target()
            target = self._offscreen = gpu.types.GPUOffScreen(size[0], size[1], format="RGBA8")
        return target

    def _free_target(self) -> None:
        target, self._offscreen = self._offscreen, None
        if target is not None:
            try:
                target.free()
            except (ReferenceError, RuntimeError):
                pass

    def _safe(self, context: Context, camera: CameraDirector) -> tuple[float, float, float, float]:
        """Where the director frames its subject: clear of the Studio's panels and, in Cinematic, the letterbox."""
        region = context.region
        try:
            x1, y1, x2, y2 = _safe_area(self.app, context)
        except (AttributeError, ReferenceError, RuntimeError, ValueError, TypeError):
            x1, y1, x2, y2 = 0., 0., float(region.width), float(region.height)
        if camera.letterbox and camera.intensity == "CINEMATIC":
            bar = region.height * LETTERBOX
            y1, y2 = max(y1, bar), min(y2, region.height - bar)
        return x1, y1, x2, y2

    def _capture(self, context: Context, size: tuple[int, int], camera: CameraDirector) -> np.ndarray | None:
        """The host 3D view as the film frames it, read back as a bottom-up RGBA array."""
        space: SpaceView3D | None = context.space_data
        if space is None or space.type != "VIEW_3D":
            return None
        region = context.region
        view_data = _view(context)
        width, height = size
        target = self._target(size)
        # Each offscreen draw frees the scene's video textures; hold them still while filming (like the previews).
        preview_video_still.hold()
        with _host_context(context) as host:
            scene, layer = host.scene, host.view_layer
            if view_data.view_perspective == "CAMERA" and scene.camera is not None:
                # The scene camera's own lens, at the film's aspect.
                view = scene.camera.matrix_world.inverted()
                projection = scene.camera.calc_matrix_camera(host.evaluated_depsgraph_get(), x=width, y=height)
            else:
                view = view_data.view_matrix.copy()
                projection = Matrix(film_projection(view_data.window_matrix, (region.width, region.height),
                                                    self._safe(context, camera), size))
            if space.shading.type == "RENDERED" and scene.render.engine not in OFFSCREEN_ENGINES:
                look = (("shading", "type", "MATERIAL"), ("shading", "use_scene_world", True),
                        ("shading", "use_scene_lights", True), ("shading", "render_pass", "COMBINED"),
                        ("shading", "use_dof", False), ("shading", "use_compositor", "DISABLED"), *CLEAN)
                with borrow_view(look) as (private, private_region):
                    target.draw_view3d(scene, layer, private, private_region, view, projection,
                                       do_color_management=True, draw_background=True)
            else:
                with _borrowed(space, CLEAN):
                    target.draw_view3d(scene, layer, space, region, view, projection, do_color_management=True,
                                       draw_background=True)
        with target.bind():
            pixels = gpu.state.active_framebuffer_get().read_color(0, 0, width, height, 4, 0, "UBYTE")
        return np.asarray(pixels, dtype=np.uint8).reshape(height, width, 4)

    # Lifecycle --------------------------------------------------------------------------------------------------
    def close(self) -> None:
        """Stop: a take still filming or encoding is abandoned (its ffmpeg or Blender encoder killed, temp files
        deleted); a saved film stays."""
        self._closed = True
        for writer in (self._take.writer if self._take is not None else None, self._film):
            if writer is not None and writer.snapshot()[0] in {"recording", "finishing"}:
                writer.abort()
        self._take = None
        self._job = None
        self._film = None
        self._free_target()
        overlay = self.app.__dict__.get("director_overlay") if self.app is not None else None
        if overlay is not None and self.end_actions in overlay.end_actions:
            overlay.end_actions.remove(self.end_actions)
        self.app = None


__all__ = ["DirectorFilm"]

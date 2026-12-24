"""一键成片: the parts of the director's film that need no Blender: pacing, the film clock, the film's framing, the
encoders and the end-of-run button.

The film is made from the whole-task replay after the run (nothing is filmed while the Agent works):
``director_film.py`` plays the replay with 大师运镜 at 1x, or at ``TIMELAPSE_SPEED`` for a time-lapse, captures the
directed view on Blender's main thread and hands frames to a ``FilmWriter`` thread. The writer keeps a constant 15 fps timeline: a frame lands in the slot of its film time and a gap repeats
the previous frame, so the video lasts as long as the recording even when frames were dropped. Two encoders:

- ``PipeEncoder``: an ffmpeg executable, raw RGBA on stdin to H.264 MP4 (``ffmpeg_command``). Used only when one is
  found; the add-on does not bundle ffmpeg.
- ``SequenceEncoder``: frames as JPEG files (PNG without OpenImageIO), then a background Blender (``--factory-startup``)
  encodes them with its own FFmpeg through the sequencer (``director_film_encode.py``). Crash-isolated and always
  available, since Blender links FFmpeg itself.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import queue
import shutil
import struct
import subprocess
import threading
import time
import zlib

import numpy as np

FPS = 15
# The longest film; the recording stops there and the film is saved.
MAX_SECONDS = 600.
SIZES = {"LANDSCAPE": (1280, 720), "PORTRAIT": (720, 1280)}
# 延时摄影: the film plays the replay this many times faster.
TIMELAPSE_SPEED = 4.
# Share of the main thread capturing may take at most; heavier scenes record fewer frames (the gaps repeat).
MAIN_SHARE = .3
# Seconds of the closing shot the film keeps before it ends by itself.
FINAL_HOLD = 4.
# Frames waiting for the writer at most; a full queue drops the new frame instead of stalling Blender.
QUEUE_FRAMES = 6
JPEG_QUALITY = 92
ENCODE_SCRIPT = Path(__file__).with_name("director_film_encode.py")

Matrix4 = tuple[tuple[float, float, float, float], ...]
Frame = np.ndarray  # (height, width, 4) uint8, bottom row first (as the GPU reads it)


def film_size(mode: str) -> tuple[int, int] | None:
    """The film's pixel size for the ``director_record`` choice; None records nothing."""
    size = SIZES.get(mode)
    return None if size is None else even_size(size)


def film_orientation(orientation: str | None, setting: str) -> str:
    """The film's shape: the one asked for, else the ``director_record`` setting, else landscape (a film asked for
    with recording off still gets made)."""
    for choice in (orientation, setting):
        if choice in SIZES:
            return choice
    return "LANDSCAPE"


def replay_speed(timelapse: bool) -> float:
    return TIMELAPSE_SPEED if timelapse else 1.


def even_size(size: Sequence[int]) -> tuple[int, int]:
    """H.264 in yuv420p needs even dimensions."""
    return max(2, int(size[0]) // 2 * 2), max(2, int(size[1]) // 2 * 2)


# Pacing ---------------------------------------------------------------------------------------------------------
class FramePacer:
    """When the next frame is due: ``fps`` at most, and capturing never takes more than ``share`` of the main thread."""

    def __init__(self, fps: float = FPS, share: float = MAIN_SHARE) -> None:
        self.interval = 1. / fps
        self.share = share
        self.next = 0.

    def due(self, now: float) -> bool:
        return now >= self.next

    def captured(self, now: float, cost: float) -> None:
        """A frame was captured at ``now`` (after it was due) and took ``cost`` seconds of the main thread."""
        target = self.next + self.interval if self.next else now + self.interval
        if target <= now:
            # Behind (a stall, or the timer's granularity): keep a steady gap instead of a burst.
            target = now + self.interval * .5
        self.next = max(target, now + max(0., cost) * (1. / self.share - 1.))


class FilmClock:
    """Film time: runs only while something is directed, so pauses leave no dead air."""

    # A longer gap between two ticks (Blender busy) counts as this much film time.
    MAX_STEP = 1.

    def __init__(self) -> None:
        self.time = 0.
        self._last: float | None = None

    def update(self, now: float, running: bool) -> float:
        if running and self._last is not None:
            self.time += max(0., min(self.MAX_STEP, now - self._last))
        self._last = now if running else None
        return self.time


def frame_slot(film_time: float, fps: float = FPS) -> int:
    return int(round(max(0., film_time) * fps))


# Framing ----------------------------------------------------------------------------------------------------------
def film_rect(region: tuple[float, float], safe: tuple[float, float, float, float],
              film: tuple[int, int]) -> tuple[float, float, float, float]:
    """The film's frame on the viewport, in region pixels (top-left origin): ``(cx, cy, width, height)``.

    Centred on the safe area (where the director frames its subject, clear of the Studio's panels and the letterbox);
    its shorter side spans the safe area's shorter side. A landscape film keeps the viewport's vertical framing; a
    portrait film is a real vertical frame (the safe area's height across, more above and below), not a squeeze.
    """
    x1, y1, x2, y2 = safe
    width, height = float(region[0]), float(region[1])
    x1, x2 = max(0., min(x1, x2)), min(width, max(x1, x2))
    y1, y2 = max(0., min(y1, y2)), min(height, max(y1, y2))
    if x2 - x1 < 1. or y2 - y1 < 1.:
        x1, y1, x2, y2 = 0., 0., width, height
    side = min(x2 - x1, y2 - y1)
    aspect = film[0] / film[1]
    w, h = (side * aspect, side) if aspect >= 1. else (side, side / aspect)
    return (x1 + x2) * .5, (y1 + y2) * .5, w, h


def film_projection(window: Sequence[Sequence[float]], region: tuple[float, float],
                    safe: tuple[float, float, float, float], film: tuple[int, int]) -> Matrix4:
    """The viewport's projection narrowed (or widened) to ``film_rect``: the same lens and view, the film's aspect.

    Works for perspective and orthographic views: clip x' = (x - u·w) / hu, where ``u`` is the rect's centre and
    ``hu`` its half size in the viewport's normalized coordinates, and ``w`` is the clip-space w row.
    """
    rows = [tuple(float(v) for v in row) for row in window]
    width, height = float(region[0]), float(region[1])
    cx, cy, w, h = film_rect(region, safe, film)
    u, v = 2. * cx / width - 1., 1. - 2. * cy / height
    hu, hv = w / width, h / height
    last = rows[3]
    row0 = tuple((a - u * b) / hu for a, b in zip(rows[0], last))
    row1 = tuple((a - v * b) / hv for a, b in zip(rows[1], last))
    return row0, row1, rows[2], last


# Output -----------------------------------------------------------------------------------------------------------
def film_name(moment: datetime, mode: str) -> str:
    shape = "portrait" if mode == "PORTRAIT" else "landscape"
    return f"InfHeartOS-film-{moment:%Y%m%d-%H%M%S}-{shape}.mp4"


def unique_path(folder: Path, name: str, exists: Callable[[Path], bool] = Path.exists) -> Path:
    path = folder / name
    stem, suffix = path.stem, path.suffix
    number = 2
    while exists(path):
        path = folder / f"{stem}-{number}{suffix}"
        number += 1
    return path


def films_folder(output_dir: str, fallback: Path) -> Path:
    """``<output folder>/films``; ``fallback`` when the Studio's output folder is unset."""
    raw = str(output_dir or "").strip()
    if not raw:
        return fallback
    return Path(os.path.expandvars(os.path.expanduser(raw))) / "films"


def ffmpeg_command(executable: str, size: tuple[int, int], fps: int, output: Path) -> list[str]:
    """Raw RGBA frames (bottom row first) on stdin to an H.264 MP4 any player opens."""
    width, height = even_size(size)
    return [executable, "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{width}x{height}", "-r", str(fps), "-i", "pipe:0",
            "-vf", "vflip", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)]


def blender_encode_command(blender: str, job: Path) -> list[str]:
    return [blender, "--background", "--factory-startup", "--disable-autoexec", "--python-exit-code", "1",
            "--python", str(ENCODE_SCRIPT), "--", str(job)]


def find_ffmpeg(which: Callable[[str], str | None] = shutil.which) -> str:
    """An ffmpeg executable on PATH, or "" (the add-on bundles none; Blender's own encodes instead)."""
    return which("ffmpeg") or ""


def play_command(path: Path, system: str | None = None) -> list[str]:
    """Open the video ``path`` in the system's default player."""
    system = system or platform.system()
    if system == "Darwin":
        return ["open", str(path)]
    if system == "Windows":
        return ["explorer", str(path)]
    return ["xdg-open", str(path)]


def play(path: Path) -> bool:
    try:
        subprocess.Popen(play_command(path), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
    except OSError:
        return False
    return True


# The button beside "Back to my view" ------------------------------------------------------------------------------
@dataclass(frozen=True)
class FilmAction:
    key: str
    label: str  # English source; ``percent`` fills "{percent}"
    enabled: bool
    tooltip: str = ""
    percent: int | None = None


def film_action(state: str, progress: float | None) -> FilmAction | None:
    """offer: "Save replay" films the replay; recording: "Save replay" ends the take now; finishing: disabled with
    progress; done: "Open film"."""
    if state == "offer":
        return FilmAction("film_make", "Save replay", True, "Replay this task with camera work and save it as a video")
    if state == "recording":
        return FilmAction("film_save", "Save replay", True, "Stop recording and save the video now")
    if state == "finishing":
        if progress is None:
            return FilmAction("film_save", "Saving replay…", False)
        return FilmAction("film_save", "Saving replay {percent}%", False,
                          percent=max(0, min(99, int(progress * 100))))
    if state == "done":
        return FilmAction("film_open", "Open film", True, "Play the saved replay")
    return None


# Encoders ---------------------------------------------------------------------------------------------------------
def encode_png(rgb: np.ndarray) -> bytes:
    """An 8-bit RGB PNG of a top-down (height, width, 3) array; fast zlib level, for when OpenImageIO is missing."""
    height, width, _channels = rgb.shape
    raw = np.empty((height, 1 + width * 3), dtype=np.uint8)
    raw[:, 0] = 0
    raw[:, 1:] = rgb.reshape(height, -1)

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw.tobytes(), 1))
            + chunk(b"IEND", b""))


def write_png(frame: Frame, path: Path) -> None:
    path.write_bytes(encode_png(np.ascontiguousarray(frame[::-1, :, :3])))


class EncoderError(RuntimeError):
    pass


class PipeEncoder:
    """ffmpeg on a pipe: frames stream in as they come, the MP4 is ready when stdin closes. The partial file and
    the log stay in ``work`` (temp); only the finished film reaches ``output``."""

    def __init__(self, executable: str, size: tuple[int, int], output: Path, work: Path, fps: int = FPS) -> None:
        self.output = output
        work.mkdir(parents=True, exist_ok=True)
        self._partial = work / "film.partial.mp4"
        self._log = work / "ffmpeg.log"
        self._last = b""
        self._log_file = self._log.open("wb")
        try:
            self._process = subprocess.Popen(ffmpeg_command(executable, size, fps, self._partial),
                                             stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=self._log_file)
        except OSError:
            self._log_file.close()
            self._log.unlink(missing_ok=True)
            raise

    def write(self, frame: Frame) -> None:
        self._last = frame.tobytes()
        self._send(self._last, 1)

    def repeat_last(self, repeats: int) -> None:
        if self._last:
            self._send(self._last, repeats)

    def _send(self, data: bytes, repeats: int) -> None:
        try:
            for _ in range(repeats):
                self._process.stdin.write(data)
        except (BrokenPipeError, OSError, ValueError) as error:
            raise EncoderError(f"ffmpeg stopped: {self._tail()}") from error

    def finish(self, progress: Callable[[float | None], None], cancelled: threading.Event) -> Path:
        progress(None)
        try:
            self._process.stdin.close()
        except OSError:
            pass
        while self._process.poll() is None:
            if cancelled.wait(.1):
                self.abort()
                raise EncoderError("cancelled")
        self._log_file.close()
        if self._process.returncode or not self._partial.is_file():
            raise EncoderError(f"ffmpeg failed ({self._process.returncode}): {self._tail()}")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(self._partial), str(self.output))
        return self.output

    def _tail(self) -> str:
        try:
            self._log_file.flush()
            return self._log.read_text(errors="replace")[-400:].strip()
        except (OSError, ValueError):
            return ""

    def abort(self) -> None:
        _stop(self._process)
        try:
            self._log_file.close()
        except OSError:
            pass
        for path in (self._partial, self._log):
            path.unlink(missing_ok=True)


class SequenceEncoder:
    """Frames as files in a work folder, then a background Blender encodes them (``director_film_encode.py``)."""

    def __init__(self, work: Path, size: tuple[int, int], output: Path, blender: str,
                 save: Callable[[Frame, Path], None] = write_png, extension: str = ".png", fps: int = FPS) -> None:
        self.work, self.size, self.output, self.blender, self.fps = work, even_size(size), output, blender, fps
        self._save, self._extension = save, extension
        self._frames: list[str] = []  # one file name per film frame; a repeat names the same file again
        self._written = 0
        self._process: subprocess.Popen | None = None
        (work / "frames").mkdir(parents=True, exist_ok=True)

    @property
    def frames(self) -> tuple[str, ...]:
        return tuple(self._frames)

    def write(self, frame: Frame) -> None:
        name = f"f{self._written:06d}{self._extension}"
        self._save(frame, self.work / "frames" / name)
        self._written += 1
        self._frames.append(name)

    def repeat_last(self, repeats: int) -> None:
        if self._frames and repeats > 0:
            self._frames.extend([self._frames[-1]] * repeats)

    def job(self) -> dict:
        return {"frames_dir": str(self.work / "frames"), "frames": self._frames, "fps": self.fps,
                "size": list(self.size), "output_dir": str(self.work / "out"),
                "progress": str(self.work / "progress.txt")}

    def finish(self, progress: Callable[[float | None], None], cancelled: threading.Event) -> Path:
        if not self._frames:
            raise EncoderError("no frames")
        if not self.blender or not Path(self.blender).is_file():
            raise EncoderError("Blender executable not found")
        progress(0.)
        job = self.work / "job.json"
        job.write_text(json.dumps(self.job()))
        (self.work / "out").mkdir(exist_ok=True)
        with (self.work / "encode.log").open("wb") as log:
            self._process = subprocess.Popen(blender_encode_command(self.blender, job), stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT)
            total = len(self._frames)
            while self._process.poll() is None:
                if cancelled.wait(.2):
                    _stop(self._process)
                    raise EncoderError("cancelled")
                try:
                    done = int((self.work / "progress.txt").read_text().strip() or 0)
                except (OSError, ValueError):
                    continue
                progress(min(.99, done / max(1, total)))
        movies = sorted((self.work / "out").glob("*.mp4"))
        if self._process.returncode or not movies:
            try:
                tail = (self.work / "encode.log").read_text(errors="replace")[-600:].strip()
            except OSError:
                tail = ""
            raise EncoderError(f"Blender could not encode the film ({self._process.returncode}): {tail}")
        self.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(movies[0]), str(self.output))
        return self.output

    def abort(self) -> None:
        if self._process is not None:
            _stop(self._process)


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    try:
        if process.stdin is not None:
            process.stdin.close()
    except OSError:
        pass
    process.terminate()
    try:
        process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


# The writer thread ------------------------------------------------------------------------------------------------
class FilmWriter:
    """Frames from the main thread to the encoder, on its own thread; ``finish`` encodes the rest in the background.

    States: "recording" → "finishing" → "done" | "failed" (``abort`` makes it "failed" with "cancelled").
    """

    def __init__(self, encoder: PipeEncoder | SequenceEncoder, cleanup: Callable[[], None] = lambda: None,
                 fps: int = FPS) -> None:
        self._encoder = encoder
        self._cleanup = cleanup
        self._fps = fps
        self._queue: queue.Queue = queue.Queue(maxsize=QUEUE_FRAMES)
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self.state = "recording"
        self.progress: float | None = None
        self.path: Path | None = None
        self.error = ""
        self.frames = 0  # film frames written (repeats included)
        self.dropped = 0
        self._last_slot = -1
        self._end_at: float | None = None
        self._thread = threading.Thread(target=self._run, name="DirectorFilmWriter", daemon=True)
        self._thread.start()

    def snapshot(self) -> tuple[str, float | None, Path | None, str]:
        with self._lock:
            return self.state, self.progress, self.path, self.error

    def offer(self, film_time: float, frame: Frame) -> bool:
        """Queue a frame without waiting; False when the writer is behind (the frame is dropped)."""
        if self.state != "recording":
            return False
        try:
            self._queue.put_nowait((film_time, frame))
        except queue.Full:
            self.dropped += 1
            return False
        return True

    def finish(self, film_time: float) -> None:
        """No more frames: hold the last one until ``film_time``, then encode the film."""
        with self._lock:
            if self.state != "recording":
                return
            self.state = "finishing"
            self._end_at = film_time

    def abort(self) -> None:
        self._cancelled.set()
        with self._lock:
            if self.state in {"recording", "finishing"}:
                self.state, self.error = "failed", "cancelled"
        self._encoder.abort()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)

    def _set_progress(self, value: float | None) -> None:
        with self._lock:
            self.progress = value

    def _run(self) -> None:
        try:
            while True:
                try:
                    film_time, frame = self._queue.get(timeout=.1)
                except queue.Empty:
                    film_time = frame = None
                if self._cancelled.is_set():
                    return
                if frame is not None:
                    self._write(film_time, frame)
                    continue
                with self._lock:
                    end = self._end_at
                # ``offer`` takes nothing once finishing: an empty queue then holds no more frames.
                if end is not None and self._queue.empty():
                    self._pad(end)
                    break
            if self.frames == 0:
                raise EncoderError("no frames")
            path = self._encoder.finish(self._set_progress, self._cancelled)
            with self._lock:
                self.path, self.state, self.progress = path, "done", 1.
        except Exception as error:  # noqa: BLE001 - the writer thread reports every failure as the film's state
            self._encoder.abort()
            with self._lock:
                self.state = "failed"
                self.error = self.error or str(error)
        finally:
            self._cleanup()

    def _write(self, film_time: float, frame: Frame) -> None:
        slot = frame_slot(film_time, self._fps)
        if self.frames:
            gap = slot - self._last_slot
            if gap <= 0:
                # Two frames in one slot: the newer one is not shown.
                return
            if gap > 1:
                # Dropped or skipped frames: the previous picture stays on screen.
                self._encoder.repeat_last(gap - 1)
                self.frames += gap - 1
        self._encoder.write(frame)
        self.frames += 1
        self._last_slot = slot

    def _pad(self, film_time: float) -> None:
        repeats = frame_slot(film_time, self._fps) - self._last_slot
        if self.frames and repeats > 0:
            self._encoder.repeat_last(repeats)
            self.frames += repeats
            self._last_slot += repeats


def wait_until(predicate: Callable[[], bool], timeout: float, step: float = .05) -> bool:
    """Poll ``predicate`` (tests and probes)."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


__all__ = ["FINAL_HOLD", "FPS", "FilmAction", "FilmClock", "FilmWriter", "FramePacer", "MAX_SECONDS", "PipeEncoder",
           "SequenceEncoder", "TIMELAPSE_SPEED", "blender_encode_command", "even_size", "ffmpeg_command", "film_action",
           "film_name", "film_orientation", "film_projection", "film_rect", "film_size", "films_folder", "find_ffmpeg",
           "frame_slot", "play", "play_command", "replay_speed", "unique_path"]

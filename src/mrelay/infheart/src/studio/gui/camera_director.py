"""大师运镜 on the viewport: moves the 3D view through the shots the director picks (``agent/visibility/director``).

Only the view moves (``RegionView3D``); no scene data, camera object or selection changes. Each shot has a base pose
(where it frames its subject from) and a motion on top (an orbit, a breath, a push-in), and the camera eases from
where it is into the moving pose. The user's navigation takes the camera over; it hands back after the chosen delay.
When the run ends the camera stays on the reveal (with a way back to the view the run started from) or goes back by
itself. Runs on Blender's main thread from the Studio's TIMER.

The camera style (``director_heroes``) may give the main view a move of its own instead of the director's shots
(``VIEW_MOVES``, no extra renders): a top-down orthographic map over everything made and coming (MAP), a slow
turntable around it (ORBIT), or over the shoulder of the hero at work (POV). The closing reveal stays the director's.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import asin, atan2, cos, isfinite, pi, radians, sin, tau
import threading
from time import monotonic
from typing import TYPE_CHECKING

import bpy
from mathutils import Vector

from . import effects_policy
from .hero_views_layout import VIEW_STYLES
from .os_header_layout import header_unit
from .scene_focus import ViewState, _apply, _identity, _projection, _read_view, _safe_area, _same_view, _view
from .scene_focus_geometry import add, basis_quaternion, cross, fit_points, rotate, scale, slerp, sub, unit
from .scene_focus_navigation import interrupts_focus
from ..agent.visibility.director import COMPLETED, DIRECTOR, REPLAY_SOURCE, Settings, Shot, Signals, Subject, collect
from ...utils import get_pref

if TYPE_CHECKING:
    from bpy.types import Context, Event

    from ..panels.app import AIStudio

# Seconds a quiet hold lasts after something other than the user (a demo step, a capture) moved the view.
QUIET_HOLD = 1.2
# Going home, and how long the closing shot rests before the "go back by itself" ending takes the camera home.
HOME_SECONDS = .8
RETURN_AFTER = 3.
# Frame styles the overlay draws around the stage (``director_frame``); only the letterbox bars take room from the
# framing.
FRAMES = ("OFF", "BARS", "CORNERS", "VIGNETTE", "EDGE", "PILL")
# Where a frame is drawn (``director_frame_scope``): AUTO puts the edge, the vignette and the bars around the whole
# workspace (under the panels) and keeps the viewfinder corners on the free view they film.
FRAME_SCOPES = ("AUTO", "FULL", "STAGE")
_WORKSPACE_FRAMES = frozenset({"BARS", "VIGNETTE", "EDGE"})
# What an Agent screenshot shows (``director_photo``).
PHOTO_MODES = ("PHOTO", "FLASH", "OFF")
# Letterbox share of the free viewport height, top and bottom (the overlay draws the bars; framing keeps clear of
# them), and the least height in UI units: the slate's line must fit.
LETTERBOX = .08
LETTERBOX_MIN = 34.
# The slate pill of the other frames: its text size and padding, and its inset from the stage's top-left (UI units);
# the viewfinder corners stand CORNER_INSET in and the slate sits inside the top-left one.
SLATE_PX = 17.
SLATE_PAD = 9.
SLATE_INSET = 14.
CORNER_INSET = 16.
CORNER_SLATE = (14., 12.)
# The main view's own styles re-read what is made and coming this often (seconds), and frame it again once it
# reaches this share past the framed bounds (or shrinks to half).
EVERYTHING_EVERY = .5
REFIT_SLACK = .08
# A hero's view: the first hero's heading from the home view and the turn between heroes (degrees).
POV_TURN = -25.
POV_STEP = 72.
# Objects read per shot at most.
_MAX_OBJECTS = 240
_GEOMETRY = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME", "GPENCIL",
                       "GREASEPENCIL", "EMPTY"})

# Per shot: transition seconds (cinematic), yaw turn and pitch (degrees, None keeps the current pitch), how much
# room around the subject (fit margin) and how much bigger the framed box is than the subject.
@dataclass(frozen=True)
class Style:
    transition: float
    turn: float = 0.
    pitch: float | None = None
    margin: float = .2
    grow: float = 1.
    orbit: float = 0.  # degrees per second
    breath: float = 0.  # share of the distance
    push: float = 0.  # share of the distance per second (negative: pulls back)
    push_limit: float = .15
    third: bool = False  # the subject on the right third


STYLES: dict[str, Style] = {
    "think": Style(1.4, orbit=.8, breath=.025),
    "observe": Style(1.2, pitch=28., margin=.3, orbit=6.),
    "act": Style(.9, turn=10., margin=.3, grow=1.2, push=.015, third=True),
    "shot": Style(.35),
    "wait": Style(.45, turn=18., pitch=22., margin=.3, grow=1.8, orbit=4.),
    "tour": Style(1.2, turn=12., pitch=26., margin=.3, grow=1.6, orbit=3.),
    "reveal": Style(1.6, turn=-15., pitch=38., margin=.3, grow=1.45, push=-.03, push_limit=.25),
    "replay": Style(.8, turn=8., margin=.3, grow=1.3, push=.02, third=True),
}
CALM = {"transition": 1.5, "angle": .5, "motion": .45}
# The main view's own styles: a still top-down map, a slow turntable, over a hero's shoulder.
VIEW_MOVES: dict[str, Style] = {
    "MAP": Style(1.2, margin=.16),
    "ORBIT": Style(1.4, pitch=28., margin=.18, orbit=6.),
    "POV": Style(.9, pitch=14., margin=.12, grow=1.15, push=.012, push_limit=.1, third=True),
}


def yaw_pitch(rotation) -> tuple[float, float]:
    """The view's heading about Z and its height angle (radians), from where the eye sits."""
    back = rotate(rotation, (0., 0., 1.))
    return atan2(back[0], -back[1]), asin(max(-1., min(1., back[2])))


def view_rotation(yaw: float, pitch: float) -> tuple:
    back = (sin(yaw) * cos(pitch), -cos(yaw) * cos(pitch), sin(pitch))
    right = unit(cross((0., 0., 1.), back))
    up = cross(back, right)
    return basis_quaternion(right, up, back)


def letterbox_height(height: float, unit: float) -> float:
    """Each letterbox bar's height over a free view ``height`` tall (same units)."""
    return min(height * .2, max(height * LETTERBOX, LETTERBOX_MIN * unit))


def slate_band(frame: str, height: float, unit: float) -> float:
    """How far from the stage's top the frame's slate reaches (the bar, or the pill and its inset): notes and tags
    under it start there."""
    if frame == "BARS":
        return letterbox_height(height, unit)
    if frame == "OFF":
        return 0.
    return (slate_corner(frame)[1] + SLATE_PX + SLATE_PAD * 2) * unit


def frame_area(frame: str, scope: str) -> str:
    """"full" (the whole workspace) or "stage" (the free view between the panels) for this frame style."""
    if scope == "FULL":
        return "full"
    if scope == "STAGE":
        return "stage"
    return "full" if frame in _WORKSPACE_FRAMES else "stage"


def slate_corner(frame: str) -> tuple[float, float]:
    """The slate pill's top-left from the stage's top-left (UI units): inside the viewfinder corner, else inset."""
    if frame == "CORNERS":
        return CORNER_INSET + CORNER_SLATE[0], CORNER_INSET + CORNER_SLATE[1]
    return SLATE_INSET + 2., SLATE_INSET


def heading(rotation) -> float:
    """The view's heading about Z (radians), also when it looks straight down."""
    right = rotate(rotation, (1., 0., 0.))
    return atan2(right[1], right[0])


def top_rotation(yaw: float) -> tuple:
    """Looking straight down, the screen's right pointing along ``yaw``."""
    return basis_quaternion((cos(yaw), sin(yaw), 0.), (-sin(yaw), cos(yaw), 0.), (0., 0., 1.))


def map_yaw(yaw: float) -> float:
    """The map keeps the nearest quarter turn of the heading, so it reads square and turns least."""
    return round(yaw / (pi * .5)) * pi * .5


def ortho_spans(fx: float, fy: float) -> tuple[float, float]:
    """Perspective focal factors to the orthographic width and height seen per unit view distance (and back)."""
    return 2. / max(1e-9, fx), 2. / max(1e-9, fy)


def bounds_of(points: list[tuple]) -> tuple[tuple, tuple] | None:
    if not points:
        return None
    return (tuple(min(p[i] for p in points) for i in range(3)), tuple(max(p[i] for p in points) for i in range(3)))


def needs_refit(old: tuple[tuple, tuple] | None, new: tuple[tuple, tuple] | None, slack: float = REFIT_SLACK) -> bool:
    """Whether what is framed outgrew the framed bounds by more than ``slack`` of their size, or shrank to half."""
    if new is None:
        return False
    if old is None:
        return True
    (lo, hi), (new_lo, new_hi) = old, new
    size = max(1e-6, *(b - a for a, b in zip(lo, hi)))
    room = size * slack
    if any(n < o - room for n, o in zip(new_lo, lo)) or any(n > o + room for n, o in zip(new_hi, hi)):
        return True
    new_size = max(1e-6, *(b - a for a, b in zip(new_lo, new_hi)))
    return new_size < size * .5


def turntable_points(points: list[tuple], samples: int = 12) -> list[tuple]:
    """A cylinder around the points' footprint: framing it fits at every heading of a turntable."""
    bounds = bounds_of(points)
    if bounds is None:
        return []
    (x1, y1, z1), (x2, y2, z2) = bounds
    cx, cy = (x1 + x2) * .5, (y1 + y2) * .5
    radius = max(.05, ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** .5 * .5)
    ring = [(cx + radius * cos(tau * i / samples), cy + radius * sin(tau * i / samples)) for i in range(samples)]
    return [(x, y, z) for x, y in ring for z in (z1, z2)]


def pov_heading(home_yaw: float, seat: int) -> float:
    """Where a hero's view looks from: each hero (its color slot) has a side of its own around the work."""
    return home_yaw + radians(POV_TURN + POV_STEP * seat)


def hero_seat(slot: int, actor: str) -> int:
    """A hero's side for its view: its color slot, else a stable pick from its id."""
    if slot >= 0:
        return slot
    return sum(map(ord, actor)) % 5 if actor else 0


def ease(t: float) -> float:
    t = max(0., min(1., t))
    return t * t * (3 - 2 * t)


def subject_points(subject: Subject) -> list[tuple]:
    """World points that bound the subject: a placeholder's box, or the objects' boxes (a group's parts)."""
    if subject.point is not None:
        x, y, z = subject.point
        if len(subject.dims) == 3:
            w, d, h = subject.dims
        else:
            w = d = h = max(float(subject.size), .05)
        return [(x + sx * w * .5, y + sy * d * .5, z + sz * h) for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)]
    points: list[tuple] = []
    seen = 0
    for name in subject.objects:
        # The whole-task replay shows its own (linked) objects under the scene's names.
        obj = REPLAY_SOURCE.object(name) or bpy.data.objects.get(name)
        if obj is None:
            continue
        stack = [obj]
        while stack and seen < _MAX_OBJECTS:
            item = stack.pop()
            seen += 1
            stack.extend(item.children)
            try:
                if not item.visible_get():
                    continue
            except RuntimeError:
                continue
            if item.type == "EMPTY":
                if not item.children:
                    points.append(tuple(item.matrix_world.translation))
                continue
            if item.type not in _GEOMETRY:
                continue
            matrix = item.matrix_world
            points.extend(tuple(matrix @ Vector(corner)) for corner in item.bound_box)
    return points


def _grow(points: list[tuple], factor: float) -> list[tuple]:
    if factor == 1. or not points:
        return points
    low = tuple(min(p[i] for p in points) for i in range(3))
    high = tuple(max(p[i] for p in points) for i in range(3))
    centre = tuple((a + b) * .5 for a, b in zip(low, high))
    return [add(centre, scale(sub(p, centre), factor)) for p in points]


@dataclass
class _Move:
    take: int
    kind: str
    start: ViewState
    base: ViewState
    style: Style
    began: float
    transition: float
    motion: float  # motion scale (calm lowers it, reduce motion stops it)
    # What the move frames: a director shot's take, or a main-view style and its framing.
    key: tuple = ()


class CameraDirector:
    """Drives the view from the director's shots; the overlay reads its state."""

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self._closed = False
        self._move: _Move | None = None
        self._expected: ViewState | None = None
        self._identity: tuple | None = None
        # Where the view was before the director first moved it, and its host.
        self._home: ViewState | None = None
        self._home_identity: tuple | None = None
        self._going_home: _Move | None = None
        self._home_requested = False
        # The user looks through the scene camera or a locked (2D, board) view: the director keeps its hands off.
        self._hands_off = False
        self._takeover_until = 0.
        self._takeover_forever = False
        self._quiet_until = 0.
        self.shot: Shot | None = None
        self.intensity = "OFF"
        self.reduced = False
        self.frame = "CORNERS"
        self.frame_scope = "AUTO"
        # What an Agent screenshot shows: a photo of what it saw, only the shutter flash, or nothing.
        self.photo = "PHOTO"
        # The main view's own style ("MAP", "ORBIT", "POV"), else "": the director's shots.
        self.view_style = ""
        self.hand_back = 5.
        self.end = "RETURN"
        # What is made and coming, for the map and the turntable: its points, when they were read, the bounds the
        # current move frames and a counter that changes the move's key when they are framed again.
        self._everything: list[tuple] = []
        self._everything_at = -10.
        self._framed: tuple[tuple, tuple] | None = None
        self._framed_style = ""
        self._framings = 0
        # The map turned the view orthographic: the director's next shot goes back to perspective.
        self._made_ortho = False

    # State the overlay reads ---------------------------------------------------------------------------------
    @property
    def letterbox(self) -> bool:
        """The letterbox bars are the frame: framing keeps clear of them."""
        return self.frame == "BARS"

    @property
    def directing(self) -> bool:
        return self.shot is not None and self.intensity != "OFF" and not self._hands_off

    @property
    def taken_over(self) -> bool:
        return self._takeover_forever or monotonic() < self._takeover_until

    @property
    def takeover_left(self) -> float:
        return -1. if self._takeover_forever else max(0., self._takeover_until - monotonic())

    @property
    def camera_state(self) -> str:
        """The slate's camera button: "running", "paused" (the user moved; it goes on by itself) or "stopped"
        (no camera work for the rest of this run until 「开始运镜」)."""
        if self._takeover_forever:
            return "stopped"
        return "paused" if monotonic() < self._takeover_until else "running"

    @property
    def can_go_home(self) -> bool:
        return (self._home is not None and self.shot is not None and self.shot.final and self._going_home is None
                and not self._home_requested)

    # Settings ------------------------------------------------------------------------------------------------
    def settings(self) -> Settings:
        prefs = get_pref()
        self.reduced = effects_policy.reduced_motion()
        self.frame = str(prefs.director_frame)
        self.frame_scope = str(prefs.director_frame_scope)
        self.photo = str(prefs.director_photo)
        style = str(prefs.director_heroes)
        self.view_style = style if style in VIEW_STYLES else ""
        hand_back = str(prefs.director_hand_back)
        self.hand_back = -1. if hand_back == "NEVER" else float(hand_back) if hand_back.isdigit() else 5.
        self.end = str(prefs.director_end)
        return Settings(str(prefs.director_demo), str(prefs.director_agent), bool(prefs.director_tour),
                        bool(prefs.director_highlights))

    # Runs ------------------------------------------------------------------------------------------------------
    @staticmethod
    def run_started(session_id: str, *, demo: bool) -> None:
        DIRECTOR.run_started(session_id, monotonic(), demo=demo)

    @staticmethod
    def run_finished(session_id: str, status: str = "completed") -> None:
        DIRECTOR.run_finished(session_id, monotonic(), status)

    # Input ---------------------------------------------------------------------------------------------------
    def observe_event(self, context: Context, event: Event, *, ui_blocked: bool = False) -> None:
        if self._closed or ui_blocked or not interrupts_focus(event):
            return
        if self.shot is None and self._going_home is None and not self._home_requested:
            return
        self._going_home = None
        self._home_requested = False
        if self.shot is not None and self.shot.final:
            # After the run the camera is the user's again.
            self._finish(go_home=False)
            return
        self.take_over()

    def take_over(self) -> None:
        if self.hand_back < 0:
            self._takeover_forever = True
        else:
            self._takeover_until = monotonic() + self.hand_back
        self._move = None

    def stop_for_run(self) -> None:
        """「停止运镜」 on the slate: the view stays the user's for the rest of the run, until 「开始运镜」."""
        self._takeover_forever = True
        self._takeover_until = 0.
        self._move = None

    def hand_back_now(self) -> None:
        """"继续运镜 / 开始运镜" (takeover note or slate): the camera resumes the current shot."""
        self._takeover_forever = False
        self._takeover_until = 0.
        self._move = None

    def back_to_my_view(self) -> None:
        """"Back to my view" after the run: stop directing and glide to the view the run started from."""
        self._finish(go_home=True)

    def _go_home(self) -> None:
        """Glide home from the next tick, which runs in the host's own context."""
        if self._home is None:
            self._finish(go_home=False)
            return
        self._home_requested = True

    def _start_home(self, context: Context) -> None:
        self._home_requested = False
        if self._home is None or _identity(context) != self._home_identity:
            self._home = self._home_identity = None
            return
        current = _read_view(context)
        self._going_home = _Move(-1, "home", current, self._home, Style(HOME_SECONDS), monotonic(),
                                 0. if self.reduced else HOME_SECONDS, 0.)
        self._expected = current

    def _finish(self, *, go_home: bool) -> None:
        DIRECTOR.end_closing()
        self.shot = None
        self._move = None
        self._takeover_forever = False
        self._takeover_until = 0.
        self._framed = None
        self._made_ortho = False
        if go_home:
            self._go_home()
        else:
            self._home = self._home_identity = None

    def cancel(self) -> None:
        self._move = None
        self._going_home = None

    def close(self) -> None:
        self.cancel()
        DIRECTOR.forget()
        self.shot = None
        self._home = None
        self._closed = True
        self.app = None

    # Tick ----------------------------------------------------------------------------------------------------
    def tick(self, context: Context) -> None:
        if self._closed or threading.current_thread() is not threading.main_thread():
            return
        try:
            if self._home_requested and context.space_data.type == "VIEW_3D":
                self._start_home(context)
            if self._going_home is not None:
                self._glide_home(context)
                return
            settings = self.settings()
            signals = collect()
            shot = DIRECTOR.update(signals, settings)
            self.intensity = DIRECTOR.intensity
            if shot is None or self.intensity == "OFF":
                if self.shot is not None and not DIRECTOR.active():
                    # A stopped run has no closing: the camera stays where it is, or goes home when the end
                    # setting says so.
                    status, _at = DIRECTOR.last_end()
                    if status and status not in COMPLETED and self.end == "RETURN" and self._home is not None:
                        self._finish(go_home=True)
                    else:
                        self._home = self._home_identity = None
                self._hands_off = False
                self.shot = None
                self._move = None
                self._framed, self._framed_style = None, ""
                return
            self.shot = shot
            if context.space_data.type != "VIEW_3D":
                return
            identity = _identity(context)
            if self._identity is not None and identity != self._identity:
                # Another file, scene or editor: start over from there.
                self._move = None
                self._home = self._home_identity = None
            self._identity = identity
            scene_focus = self.app.scene_focus
            if scene_focus is not None and scene_focus.is_animating:
                self._quiet_until = monotonic() + QUIET_HOLD
                self._move = None
                return
            now = monotonic()
            current = _read_view(context)
            if self._expected is not None and self._move is not None and not _same_view(current, self._expected):
                # Something else moved the view (a demo step, a capture, a key the Studio does not see): hold quiet.
                self._quiet_until = now + QUIET_HOLD
                self._move = None
            if self.taken_over or now < self._quiet_until:
                self._expected = None
                return
            if self._takeover_until and not self._takeover_forever:
                self._takeover_until = 0.
            if self._home is None:
                # Looking through the scene camera or a locked view is the user's own framing: leave it alone.
                self._hands_off = current.perspective == "CAMERA" or current.lock_rotation
                if self._hands_off:
                    self._move = None
                    return
                self._home, self._home_identity = current, identity
            if (shot.final and self.end == "RETURN" and self._move is not None and self._move.take == shot.take
                    and now - self._move.began >= self._move.transition + RETURN_AFTER):
                self._finish(go_home=True)
                return
            # The closing reveal and its replay stay the director's in every style.
            style = self.view_style if shot.kind not in {"reveal", "replay"} else ""
            if style:
                key, subject = self._view_key(context, style, shot, signals, now)
            else:
                key, subject = ("shot", shot.take), shot.subject
            move = self._move
            if move is None or move.key != key:
                move = self._move = (self._begin_view(context, style, shot, subject, current, now, key) if style
                                     else self._begin(context, shot, current, now))
                if move is None:
                    return
            self._play(context, move, now)
        except (AttributeError, ReferenceError, RuntimeError, ValueError, TypeError, ZeroDivisionError):
            # A view that went away or a subject that cannot be framed: wait for the next shot.
            self._move = None
            self._expected = None

    def _pacing(self, style: Style) -> tuple[float, float, float]:
        """The angle, transition and motion scales of a move in the current intensity."""
        calm = self.intensity == "CALM"
        angle = CALM["angle"] if calm else 1.
        transition = 0. if self.reduced else style.transition * (CALM["transition"] if calm else 1.)
        motion = 0. if self.reduced else (CALM["motion"] if calm else 1.)
        return angle, transition, motion

    @staticmethod
    def _start(context: Context, current: ViewState) -> ViewState:
        """Where a move starts: the current view, seen from the scene camera's place when looking through it."""
        if current.perspective != "CAMERA":
            return current
        view = _view(context)
        inverse = view.view_matrix.inverted()
        rotation = tuple(inverse.to_quaternion())
        return replace(current, rotation=rotation, perspective="PERSP",
                       location=sub(tuple(inverse.translation), scale(rotate(rotation, (0, 0, 1)), current.distance)))

    def _begin(self, context: Context, shot: Shot, current: ViewState, now: float) -> _Move | None:
        style = STYLES.get(shot.kind, STYLES["think"])
        calm = self.intensity == "CALM"
        angle, transition, motion = self._pacing(style)
        start = self._start(context, current)
        yaw, pitch = yaw_pitch(start.rotation)
        if style.turn:
            sign = -1. if shot.take % 2 else 1.
            yaw += radians(style.turn * angle * (sign if shot.kind in {"act", "replay"} else 1.))
        if style.pitch is not None:
            target = radians(style.pitch)
            pitch += (target - pitch) * (angle if calm else 1.)
        if shot.kind in {"act", "replay"}:
            pitch = max(radians(12.), min(radians(40.), pitch))
        rotation = view_rotation(yaw, pitch) if (style.turn or style.pitch is not None or shot.kind in
                                                 {"act", "replay"}) else start.rotation
        perspective = start.perspective
        if perspective == "CAMERA" or (perspective == "ORTHO" and self._made_ortho):
            # Back from the map: the director's shots are in perspective.
            perspective = "PERSP"
        self._made_ortho = False
        base = replace(start, rotation=rotation, perspective=perspective, axis_aligned=False)
        if shot.kind not in {"shot", "think"} or not shot.subject.empty:
            points = _grow(subject_points(shot.subject), style.grow) if not shot.subject.empty else []
            if points and shot.kind != "shot":
                base = self._fit(context, base, points, style)
            elif shot.subject.empty and shot.kind == "reveal":
                base = replace(base, distance=base.distance * 1.3)
        return _Move(shot.take, shot.kind, current, base, style, now, transition, motion, ("shot", shot.take))

    # The main view's own styles ---------------------------------------------------------------------------------
    def _view_key(self, context: Context, style: str, shot: Shot, signals: Signals,
                  now: float) -> tuple[tuple, Subject]:
        """What a main-view style frames now and the key of that framing (a new key starts a new move)."""
        if style == "POV":
            subject = shot.subject
            if subject.empty:
                made = DIRECTOR.made()
                subject = Subject(objects=made[-1:]) if made else subject
            return ("POV", shot.actor, shot.slot, subject), subject
        if now - self._everything_at >= EVERYTHING_EVERY or style != self._framed_style:
            self._everything_at = now
            self._everything = self._everything_points(context, shot, signals)
            bounds = bounds_of(self._everything)
            if style != self._framed_style or needs_refit(self._framed, bounds):
                self._framed, self._framed_style = bounds, style
                self._framings += 1
        return (style, self._framings), Subject()

    def _everything_points(self, context: Context, shot: Shot, signals: Signals) -> list[tuple]:
        """Every object the run made and every placeholder still coming; at the start, the shot's subject or the
        visible scene."""
        points = subject_points(Subject(objects=DIRECTOR.made()))
        for wait in signals.waits:
            points += subject_points(Subject(point=wait.point, size=wait.size, dims=wait.dims))
        if not points and not shot.subject.empty:
            points = subject_points(shot.subject)
        if not points:
            names = tuple(obj.name for obj in context.visible_objects
                          if obj.parent is None and obj.type in _GEOMETRY)[:_MAX_OBJECTS]
            points = subject_points(Subject(objects=names))
        return points

    def _begin_view(self, context: Context, style_name: str, shot: Shot, subject: Subject, current: ViewState,
                    now: float, key: tuple) -> _Move | None:
        style = VIEW_MOVES[style_name]
        _angle, transition, motion = self._pacing(style)
        start = self._start(context, current)
        if style_name == "MAP":
            points = self._everything
            rotation, perspective = top_rotation(map_yaw(heading(start.rotation))), "ORTHO"
            self._made_ortho = True
        elif style_name == "ORBIT":
            points = turntable_points(self._everything)
            rotation, perspective = view_rotation(heading(start.rotation), radians(style.pitch)), "PERSP"
        else:
            points = _grow(subject_points(subject), style.grow) if not subject.empty else []
            home = self._home.rotation if self._home is not None else start.rotation
            yaw = pov_heading(heading(home), hero_seat(shot.slot, shot.actor))
            rotation, perspective = view_rotation(yaw, radians(style.pitch)), "PERSP"
        if style_name != "MAP":
            self._made_ortho = False
        base = replace(start, rotation=rotation, perspective=perspective, axis_aligned=False)
        if points:
            base = self._fit(context, base, points, style)
        return _Move(shot.take, style_name.lower(), current, base, style, now, transition, motion, key)

    def _fit(self, context: Context, base: ViewState, points: list[tuple], style: Style) -> ViewState:
        region = context.region
        x1, y1, x2, y2 = _safe_area(self.app, context)
        if self.letterbox and self.intensity == "CINEMATIC":
            screen_scale = region.height / max(1., float(self.app.screen_height))
            bar = letterbox_height((y2 - y1) / screen_scale, header_unit(self.app.screen_scale)) * screen_scale
            y1, y2 = y1 + bar, y2 - bar
        if style.third:
            x1 = x1 + (x2 - x1) * .3
        perspective = base.perspective
        fit = fit_points(points, base.rotation, perspective, (region.width, region.height), (x1, y1, x2, y2),
                         self._fit_projection(context, perspective), margin=style.margin, minimum_distance=.4,
                         near=float(context.space_data.clip_start))
        distance = min(fit.distance, float(context.space_data.clip_end) * .45)
        if not isfinite(distance) or distance <= 0:
            return base
        return replace(base, location=fit.location, distance=distance)

    @staticmethod
    def _fit_projection(context: Context, perspective: str) -> tuple[float, float]:
        """The projection a fit in ``perspective`` uses, also while the view still shows the other one."""
        shown = str(_view(context).view_perspective)
        if perspective == "ORTHO" and shown != "ORTHO":
            return ortho_spans(*_projection(context, "PERSP"))
        if perspective == "PERSP" and shown == "ORTHO":
            return ortho_spans(*_projection(context, "ORTHO"))
        return _projection(context, perspective)

    def _pose(self, move: _Move, now: float) -> ViewState:
        """The base pose with the shot's motion on top, ``now``."""
        style, base, t = move.style, move.base, max(0., now - move.began)
        if not move.motion:
            return base
        rotation = base.rotation
        if style.orbit:
            yaw, pitch = yaw_pitch(rotation)
            rotation = view_rotation(yaw + radians(style.orbit * move.motion * t), pitch)
        distance = base.distance
        if style.breath:
            distance *= 1. + style.breath * move.motion * sin(t * 6.2831853 / 6.)
        if style.push:
            change = max(-style.push_limit, min(style.push_limit, style.push * move.motion * t))
            distance *= 1. - change
        return replace(base, rotation=rotation, distance=distance)

    def _play(self, context: Context, move: _Move, now: float) -> None:
        target = self._pose(move, now)
        if move.transition > 0:
            eased = ease((now - move.began) / move.transition)
        else:
            eased = 1.
        # Between perspective and the map's orthographic view, the switch happens halfway.
        perspective = target.perspective if eased >= .5 or move.start.perspective == "CAMERA" else move.start.perspective
        state = replace(target,
                        rotation=slerp(move.start.rotation, target.rotation, eased),
                        location=add(scale(move.start.location, 1 - eased), scale(target.location, eased)),
                        distance=move.start.distance * (1 - eased) + target.distance * eased,
                        perspective=perspective)
        _apply(_view(context), state, space=context.space_data)
        self._expected = _read_view(context)
        if context.area is not None:
            context.area.tag_redraw()

    def _glide_home(self, context: Context) -> None:
        move = self._going_home
        current = _read_view(context)
        if self._expected is not None and not _same_view(current, self._expected):
            self._going_home = None
            self._home = self._home_identity = None
            return
        t = 1. if move.transition <= 0 else (monotonic() - move.began) / move.transition
        eased = ease(t)
        home = move.base
        state = replace(home, rotation=slerp(move.start.rotation, home.rotation, eased),
                        location=add(scale(move.start.location, 1 - eased), scale(home.location, eased)),
                        distance=move.start.distance * (1 - eased) + home.distance * eased,
                        perspective=home.perspective if t < 1. or home.perspective != "CAMERA" else "CAMERA")
        _apply(_view(context), state if t < 1. else home, camera=t >= 1., space=context.space_data)
        self._expected = _read_view(context)
        if context.area is not None:
            context.area.tag_redraw()
        if t >= 1.:
            self._going_home = None
            self._home = self._home_identity = None
            self._expected = None


__all__ = ["CameraDirector", "CORNER_INSET", "FRAMES", "FRAME_SCOPES", "frame_area", "LETTERBOX", "PHOTO_MODES", "SLATE_PAD", "SLATE_PX", "STYLES", "VIEW_MOVES",
           "bounds_of", "ease", "heading", "hero_seat", "letterbox_height", "map_yaw", "needs_refit", "ortho_spans",
           "pov_heading", "slate_band", "slate_corner", "subject_points", "top_rotation", "turntable_points", "view_rotation",
           "yaw_pitch"]

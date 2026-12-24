"""The scene view of generation placeholders: a box or a board where each generating result will land.

Draws every placeholder of ``core/generation_placeholders.py`` over the viewport: a model's or a splat's box
standing on the ground, a picture's or a clip's upright board facing the world front. Each shows the outline with
corner brackets in the requesting hero's pointer color (the user's own in the accent), the working effect chosen in
Settings (``gui/scene_box_fx.py``: a light sweep by default, or one picked at random per placeholder), a picture's
frame or a clip's sprocket holes and progress line on a board, and a label above with who asked, the name, the stage
and how long it has run (or, in Settings, an estimated percentage), plus a × that closes it. A failed placeholder
turns red; its label offers to remove it.

Each working placeholder stands in the scene as a placeholder object (``gui/generation_proxies.py``) and the drawing
follows it every frame: the user selects, moves, turns and scales it with BAS Transform, snaps, aligns and layers it,
and a click on its label selects it.

A material's placeholder has no object of its own: its box is the bounding box of the scene object the material goes
onto, following that object every frame (a click on its label selects the object). The panel that submitted it
follows its work and applies its result (``core/generation_placeholders.ATTACHED_KINDS``).

On Blender's main thread the view also keeps the tracked placeholders going (``tick``): it keeps the placeholder
objects and the registry together, reads each tracked task's progress and outcome from the generation history and
lands a finished result where its placeholder object stands (``gui/generation_landing.py``), and it publishes the
current view so new placeholders appear in front of it.

Runs on Blender's main thread with the Studio's ImGui frame: projection, drawing, events and landing.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from time import monotonic, time
from typing import TYPE_CHECKING

import bpy
from mathutils import Vector
from slimgui import imgui

from ...i18n import _T
from ...i18n.translations.agent_guide import CONTEXT as GUIDE_TCTX
from ...logger import logger
from ..agent.project_context import capture_guard
from ..core.generation_placeholders import (ACTIVE_BUILD_STATES, BUILD_ACTIONS, LANDED_LINGER, MANUAL_OWNER,
                                            PLACEHOLDERS, SPLAT_SIZE, SWITCH, VIEW, Placeholder, ViewAnchor,
                                            aspect_ratio, beat_writing, board_size, bounds_matrix, build_state,
                                            elapsed_text, estimated_progress, pinned, take_requests, world_corners)
from ...utils.board_mode import is_board_view
from ...utils.transform_drag import transform_drag_running
from ..agent.visibility.demo import DEMO
from ..clients.history.history import StudioHistory, StudioHistoryItem
from ..clients.progress_estimator import TaskProgressEstimator
from ..core.retexture_request import is_model_material_result, result_faces_blender_front
from ..core.splat import is_splat_path
from ..gui import effects_policy
from ..gui.build_state import (BAD, GOOD, WARN, beat_scale, beat_style, label_text, part_flash, pin_style, route_icon,
                               shows_close, state_actions, state_color)
from ..gui.display_scale import ui_unit
from ..gui.generation_landing import LandingError, land
from ..gui.generation_proxies import PROXIES, duplicate_mode, flat, next_frame, shows
from ..gui.material_symbols import material_icon
from ..gui.scene_box_batch import SCENE_FX_GPU, SceneFxBatch, emit as emit_scene_fx, holo_flicker
from ..gui.scene_box_fx import (DimensionLine, EffectFrame, comet_head, dimension_lines, draw_build_outline,
                                draw_corner_crosses, draw_dimensions, draw_effect, draw_effect_strokes, draw_floor_grid,
                                draw_outline, draw_part_ghost, draw_spinner, effect_for, part_corners, screen_bounds,
                                top_center)
from ..gui.scene_surfaces import scene_label, scene_label_width, surface_visuals
from ..gui.texture import TexturePool
from ..gui.typography import ACTION, CAPTION
from ..gui.window_bounds import get_scene_content_rect
from .demo_player import hero_color

if TYPE_CHECKING:
    from ..panels.app import AIStudio

Point = tuple[float, float]
Rect = tuple[float, float, float, float]
# An on-screen box as its corners (x0, y0, x1, y1).
Bounds = tuple[float, float, float, float]

_FAILED = (.973, .443, .443, 1.)
# Many placeholders at once: beyond this many working ones, a small one (under SMALL_SHAPE UI units across) shows its
# outline and progress only, and each row shows one label for all its placeholders ("×N").
CALM_ABOVE = 12
ROW_LABELS_ABOVE = 12
SMALL_SHAPE = 48.
# How often the tracked tasks are read (seconds); results land on the next read after they finish.
_FOLLOW_SECONDS = .5
# How strong the outline is under an effect that draws edges of its own.
_OUTLINE_ALPHA = {"wire": .14, "gather": .3, "holo": .35}
# A build's pin above its placeholder when many builds run at once: a round plate with its route's icon.
_PIN_PLATE = (27. / 255., 27. / 255., 34. / 255., .96)
# The plate behind a size line's words.
_DIM_PLATE = (24. / 255., 24. / 255., 31. / 255.)
# The stage word on a label, by placeholder stage and kind.
_IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".webp")
_VIDEO_EXTENSIONS = (".mp4", ".mov", ".webm", ".mkv")
_MODEL_EXTENSIONS = (".glb", ".gltf", ".fbx", ".obj", ".blend", ".usdz")


@dataclass(frozen=True)
class _Drawn:
    """One placeholder as drawn this frame: its shape on screen, its label, the label's × and a build's buttons
    (a ``core.generation_placeholders.BUILD_ACTIONS`` key and its rectangle)."""

    id: str
    body: Rect
    label: Rect
    close: Rect
    actions: tuple[tuple[str, Rect], ...] = ()


@dataclass(frozen=True)
class _Shown:
    """A placeholder whose box was drawn this frame, waiting for its label: every label stands over every box."""

    item: Placeholder
    corners: tuple[Point | None, ...]
    color: tuple[float, float, float, float]
    fade: float
    state: str
    in_view: bool
    body: Rect
    matrix: tuple[float, ...] | None
    copies: int
    effect: str
    still: bool


_NO_RECT: Rect = (0., 0., 0., 0.)


def _stage_text(item: Placeholder, now: float) -> str:
    if item.failed:
        return _T("Generation failed · {name}", GUIDE_TCTX).format(name=item.name)
    if item.stage == "placed":
        return _T("Placed · {name}", GUIDE_TCTX).format(name=item.name)
    working = {"image": _T("Picture", GUIDE_TCTX), "video": _T("Video", GUIDE_TCTX),
               "splat": _T("Splat", GUIDE_TCTX), "material": _T("Material", GUIDE_TCTX)}.get(
        item.kind, _T("Modeling", GUIDE_TCTX))
    stage = {"queued": _T("Queued", GUIDE_TCTX), "image": _T("Reference image", GUIDE_TCTX),
             "model": _T("Modeling", GUIDE_TCTX), "running": working, "placing": _T("Placing", GUIDE_TCTX),
             "landing": _T("Placing", GUIDE_TCTX)}.get(item.stage, "")
    # Seconds so far by default (most services report no progress, so a percentage is only an estimate).
    amount = (f"{int(round(item.progress * 100))}%" if SWITCH.progress == "PERCENT" else
              elapsed_text(now - item.started))
    if stage == item.name:
        # A placeholder named after its kind ("Splat") says it once.
        return _T("Generating · {name} {amount}", GUIDE_TCTX).format(name=item.name, amount=amount)
    return _T("Generating · {name} · {stage} {amount}", GUIDE_TCTX).format(name=item.name, stage=stage, amount=amount)


def task_progress(record: StudioHistoryItem) -> float:
    """A running task's progress (0–1): what its service reports, or an estimate from how long it has run."""
    reported = float(record.progress or 0.)
    reported = reported / 100. if reported > 1. else reported
    started = float(record.started_at or 0.)
    estimated = (estimated_progress(time() - started, TaskProgressEstimator.expected_seconds(record.model))
                 if started > 0 else 0.)
    return max(reported, estimated)


def target_of(context: bpy.types.Context, item: Placeholder) -> bpy.types.Object | None:
    """The scene object a material placeholder's result goes onto, while it is in the open scene."""
    scene = context.scene
    return scene.objects.get(item.target) if scene is not None and item.target else None


def _overlaps(bounds: tuple[float, float, float, float], area: tuple[float, float, float, float]) -> bool:
    """Whether two on-screen rectangles (x0, y0, x1, y1) share any point."""
    return bounds[0] <= area[2] and bounds[2] >= area[0] and bounds[1] <= area[3] and bounds[3] >= area[1]


def _inside(rect: Rect, point: Point) -> bool:
    return rect[0] <= point[0] <= rect[0] + rect[2] and rect[1] <= point[1] <= rect[1] + rect[3]


def _union(first: Rect, second: Rect, margin: float) -> Rect:
    """The rectangle holding both, ``margin`` wider on every side."""
    x0, y0 = min(first[0], second[0]) - margin, min(first[1], second[1]) - margin
    x1 = max(first[0] + first[2], second[0] + second[2]) + margin
    y1 = max(first[1] + first[3], second[1] + second[3]) + margin
    return (x0, y0, x1 - x0, y1 - y0)


def _result_file(item: StudioHistoryItem, kind: str) -> str:
    """The output of a finished task to land for a placeholder of ``kind``; "" when it has none."""
    for _mime, path in item.outputs:
        lower = str(path).lower()
        if kind == "splat" and is_splat_path(path):
            return str(path)
        if kind == "image" and lower.endswith(_IMAGE_EXTENSIONS):
            return str(path)
        if kind == "video" and lower.endswith(_VIDEO_EXTENSIONS):
            return str(path)
        if kind == "model" and lower.endswith(_MODEL_EXTENSIONS) and not is_splat_path(path):
            return str(path)
    return ""


# A manual generation's placeholder kind by its generation type; others (text, audio) get none.
_KIND_BY_TYPE = {"IMAGE_GENERATION": "image", "VIDEO_GENERATION": "video", "MODEL_GENERATION": "model",
                 "SPLAT_GENERATION": "splat"}
def place_for_tasks(records: list[StudioHistoryItem]) -> None:
    """With the placeholder switch on, a placeholder for each task a generate button just submitted, all in one
    row (their objects line up when the view next ticks). Main thread only."""
    if not SWITCH.enabled or not records:
        return
    kinds = [(record.task_id, _KIND_BY_TYPE.get(str(record.spec.generation_type), ""), dict(record.spec.params))
             for record in records]
    _place([(task_id, kind, params) for task_id, kind, params in reversed(kinds) if kind])


def _place(tasks: list[tuple[str, str, dict]]) -> None:
    """Placeholders for tasks (id, kind, request parameters) submitted together: one row, left to right."""
    tasks = [task for task in tasks if PLACEHOLDERS.of_task(task[0]) is None]
    if not tasks:
        return
    anchor = VIEW.get()
    guard = capture_guard()
    row = "manual-" + tasks[0][0]
    for task_id, kind, params in tasks:
        board = kind in {"image", "video"}
        aspect = aspect_ratio(str(params.get("aspect_ratio", "")), 16. / 9. if kind == "video" else 1.) if board else 1.
        height = board_size(anchor.distance) if board else (SPLAT_SIZE if kind == "splat" else None)
        prompt = " ".join(str(params.get("prompt", "") or "").split())
        name = (prompt[:15].rstrip() + "…" if len(prompt) > 16 else prompt) or _T(
            {"image": "Picture", "video": "Video", "splat": "Splat"}.get(kind, "Model"), GUIDE_TCTX)
        # It faces the world front, as a dropped board does; its object stands in the row (gui/generation_proxies).
        PLACEHOLDERS.track(MANUAL_OWNER, task_id, name, anchor.centre, kind=kind, size=height, aspect=aspect,
                           guard=guard, row=row)


def _provider_front(task_id: str) -> bool:
    """Whether a task's model result faces the provider's front (+X) rather than Blender's: every generated model
    but a texture result made from the user's own scene snapshot."""
    record = StudioHistory.get_instance().find_by_task_id(task_id) if task_id else None
    if record is None:
        return True
    source_task = record.spec.params.get("source_task")
    return not result_faces_blender_front(record.spec.action, source_task if isinstance(source_task, str) else "")


def _model_material_result(task_id: str) -> bool:
    record = StudioHistory.get_instance().find_by_task_id(task_id) if task_id else None
    return record is not None and is_model_material_result(record.spec.action)


class GenerationPlaceholderView:
    """Draws the placeholders where their objects stand, lets the user close them or select their objects from
    their labels, follows their tasks and lands their results."""

    def __init__(self, app: AIStudio) -> None:
        self.app = app
        self.drawn: tuple[_Drawn, ...] = ()
        self._labels: list[Rect] = []
        # A build's size numbers drawn this frame: a number that would cover one of them stays out.
        self._plates: list[Bounds] = []
        # The pin whose label the pointer opened (hovering it), and where the pointer may go while it stays open.
        self._pin_open = ""
        self._pin_reach: Rect = _NO_RECT
        # Where the pointer is this frame, while it is over the scene itself (not over a window or a popup).
        self._pointer: Point | None = None
        # A finished task's result file and its size at the last read: it lands once the size holds still.
        self._settling: dict[str, tuple[str, int]] = {}
        self._followed = 0.
        # A press on a label: its placeholder's id and whether Shift extends the selection, until the click ends.
        self._label_press: tuple[str, bool] | None = None
        # A row label's × (many placeholders share one label a row) closes the row: placeholder id → row.
        self._row_close: dict[str, str] = {}
        # For checks: the last frame's placeholders by id ("corners", "label", "color", "stage", "effect").
        self.debug_snapshot: dict = {}
        # When the builds last heard from their running conversations (they get one sign of life a second).
        self._beaten = 0.
        # This frame's view: its perspective matrix (16 numbers, row by row) and half the region's width and height.
        self._projection: tuple[tuple[float, ...], float, float] | None = None

    # ------------------------------------------------------------------ geometry

    def _take_projection(self) -> None:
        """Read the view once a frame: hundreds of placeholders project eight corners each."""
        context = self.app.context
        region, view = context.region, context.region_data
        if region is None or view is None:
            self._projection = None
            return
        self._projection = (tuple(value for row in view.perspective_matrix for value in row),
                            region.width * .5, region.height * .5)

    def _corners(self, item: Placeholder, matrix: tuple[float, ...] | None = None) -> tuple[Point | None, ...]:
        """The placeholder's corners on screen (at ``matrix`` when given), None for one behind the view; as
        ``location_3d_to_region_2d`` projects them, with this frame's matrix."""
        world = world_corners(item, matrix)
        if self._projection is None:
            return tuple(None for _corner in world)
        m, half_width, half_height = self._projection
        to_imgui = self.app.region_to_imgui_position
        points: list[Point | None] = []
        for x, y, z in world:
            w = m[12] * x + m[13] * y + m[14] * z + m[15]
            if w <= 0.:
                points.append(None)
                continue
            points.append(tuple(to_imgui((half_width + half_width * (m[0] * x + m[1] * y + m[2] * z + m[3]) / w,
                                          half_height + half_height * (m[4] * x + m[5] * y + m[6] * z + m[7]) / w))))
        return tuple(points)

    def _attached_corners(self, item: Placeholder) -> tuple[Point | None, ...] | None:
        """A material's box: its object's bounding box, where the object stands now; None when there is nothing to
        draw (the object is gone or hidden)."""
        obj = target_of(self.app.context, item)
        try:
            if obj is None or not obj.visible_get():
                return None
            box = [tuple(corner) for corner in obj.bound_box]
            matrix = bounds_matrix(flat(obj.matrix_world), tuple(min(corner[axis] for corner in box) for axis in range(3)),
                                   tuple(max(corner[axis] for corner in box) for axis in range(3)))
        except (ReferenceError, RuntimeError):
            return None
        return self._corners(item, matrix)

    def _color(self, item: Placeholder) -> tuple[float, float, float, float]:
        if item.failed:
            return _FAILED
        if item.actor:
            return hero_color(DEMO.slot(item.session_id, item.actor))
        return surface_visuals()["accent"]

    # ------------------------------------------------------------------ drawing

    def draw(self) -> None:
        self._publish_view()
        # Placeholder objects are looked up from one walk over the file's objects this frame.
        next_frame()
        items = PLACEHOLDERS.visible()
        heroes = self.app.__dict__.get("hero_views")
        if not items or heroes is not None and heroes.covers_view:
            # Under the comic panels a box drawn on the main view would point at the wrong picture.
            self.drawn, self.debug_snapshot = (), {}
            return
        self._take_projection()
        unit = ui_unit(self.app.screen_scale)
        # A box wholly off screen draws nothing (its label still keeps to the edge of the view).
        screen = imgui.get_io().display_size
        reach = 6. * unit
        screen_rect = (-reach, -reach, float(screen[0]) + reach, float(screen[1]) + reach)
        now = monotonic()
        # The effects move at the interface profile's pace (30, 45 or 60 a second), however often the view draws.
        paced = effects_policy.animation_time(now)
        reduced = effects_policy.reduced_motion()
        working = sum(1 for item in items if item.working)
        calm = working > CALM_ABOVE
        # Many builds at once: each shows a small pin rather than a label (core.generation_placeholders.pinned).
        builds = [item for item in items if item.build]
        pinned_ids = pinned(builds, now) if builds else frozenset()
        # Very many: each row shows one label for all its placeholders ("×N"), on its first placeholder. A build
        # keeps its own label: its buttons and state are its own.
        row_sizes: dict[str, int] = {}
        if working > ROW_LABELS_ABOVE:
            for item in items:
                if item.working and not item.build:
                    row_sizes[item.row] = row_sizes.get(item.row, 0) + 1
        labelled_rows: set[str] = set()
        # The row's label stands over its middle placeholder and names the row by its first one.
        row_heads: dict[str, str] = {}
        if row_sizes:
            members: dict[str, list[Placeholder]] = {}
            for item in items:
                if item.working and not item.build and item.row in row_sizes:
                    members.setdefault(item.row, []).append(item)
            row_heads = {row: sorted(group, key=lambda value: (value.started, value.index))[len(group) // 2].id
                         for row, group in members.items()}
        choice = effects_policy.placeholder_effect()
        dl = imgui.get_background_draw_list()
        # With the GPU renderer every shape's effect fills go into one batch drawn here, beneath the outlines and
        # labels drawn after it; only the few strokes some effects need stay in ImGui.
        gpu_batch = SceneFxBatch() if SCENE_FX_GPU.ready else None
        if gpu_batch is not None:
            emit_scene_fx(dl, gpu_batch)
        visuals = surface_visuals()
        # A placeholder outside the scene's free area shows no label: labels kept to the edge of the view would
        # otherwise stack there, one for every placeholder out of sight.
        safe = get_scene_content_rect(self.app)
        view_rect = (safe.x_min, safe.y_min, safe.x_max, safe.y_max)
        in_object_mode = self.app.context.mode == "OBJECT"
        drawn: list[_Drawn] = []
        snapshot: dict = {}
        # A row label's × closes its whole row: the placeholder holding the label, by id, and its row.
        self._row_close: dict[str, str] = {}
        # Labels already placed this frame: a label that would cover one moves up above it.
        self._labels: list[Rect] = []
        self._plates = []
        # The pin whose label the pointer opened last frame: it stays open while the pointer is on the pin or label.
        open_pin = self._pin_open if self._pin_open in pinned_ids else ""
        boxes: list[_Shown] = []
        for order, item in enumerate(items):
            if not PLACEHOLDERS.same_file(item.id):
                # Placed in another file: it shows there once that file is open again.
                continue
            shown_matrix = item.matrix
            if item.attached:
                attached = self._attached_corners(item)
                if attached is None:
                    continue
                corners = attached
            else:
                if item.working:
                    if not PROXIES.visible(item.id):
                        # The user hid its object: the placeholder hides with it.
                        continue
                    # Drawn where its object stands this frame (BAS Transform moves it between ticks).
                    matrix = PROXIES.matrix(item.id)
                    if matrix is not None:
                        shown_matrix = matrix
                    elif in_object_mode:
                        # Its object stands in its row on the next tick; until then there is nothing to draw.
                        continue
                corners = self._corners(item, shown_matrix)
            bounds = screen_bounds(corners)
            if bounds is None:
                continue
            # A build's state colors its box, label and pin: amber while it waits or went quiet, red once stopped,
            # green once placed (`gui/build_state.state_color`).
            state = build_state(item, now) if item.build else ""
            color = state_color(state, self._color(item)) if item.build else self._color(item)
            # A placed result's placeholder fades out over the moment it stays (generation_placeholders.LANDED_LINGER).
            fade = max(0., 1. - (now - item.ended) / LANDED_LINGER) if item.stage == "placed" else 1.
            faded = (color[0], color[1], color[2], color[3] * fade)
            effect = ("build" if item.build else
                      "gather" if item.kind == "splat" and SWITCH.splat_gathers else effect_for(choice, item.id))
            # Among many, a small placeholder keeps its outline and progress, without the moving effect.
            small = (not item.build and calm
                     and max(bounds[2] - bounds[0], bounds[3] - bounds[1]) < SMALL_SHAPE * unit)
            frame = EffectFrame(effect, item.progress, paced + order * .37, seed=hash(item.id) & 0xFFFF,
                                still=reduced or small)
            # Its copies show the same effect, at the same moment: one result landing in several places.
            copies = [self._corners(item, flat(copy.matrix_world)) for copy in
                      (PROXIES.copies(item.id) if item.working and not item.attached else ()) if shows(copy)]
            for shape in [corners, *copies]:
                shape_bounds = screen_bounds(shape)
                if shape_bounds is None or not _overlaps(shape_bounds, screen_rect):
                    continue
                if item.build:
                    # A pinned build keeps its box calm: its sizes show, over everything, while its pin's label is
                    # open.
                    self._draw_build(dl, item, shape, faded, unit, paced, state, now,
                                     sizes=item.id not in pinned_ids)
                    continue
                if not item.failed and item.stage != "placed" and not small:
                    if gpu_batch is None:
                        draw_effect(dl, shape, faded, frame, unit=unit)
                    else:
                        gpu_batch.add(shape, faded, frame, unit=unit)
                        draw_effect_strokes(dl, shape, faded, frame, unit=unit, flicker=holo_flicker(frame))
                if item.board:
                    self._draw_board_marks(dl, item, shape, faded, unit)
                # The outline stays faint under the effects that draw their own edges (the wire grows over it).
                edge = .75 if item.failed else _OUTLINE_ALPHA.get(effect, .5) if item.working else .5
                draw_outline(dl, shape, faded, unit=unit, edge_alpha=edge)
            for shape in copies:
                self._draw_copy_badge(dl, shape, color, unit, visuals)
            in_view = any(shape_bounds is not None and _overlaps(shape_bounds, view_rect)
                          for shape_bounds in map(screen_bounds, [corners, *copies]))
            boxes.append(_Shown(item, corners, color, fade, state, in_view,
                                (bounds[0], bounds[1], bounds[2] - bounds[0], bounds[3] - bounds[1]), shown_matrix,
                                len(copies), effect, frame.still))
        # Labels stand over every box: the pins first, on their boxes; then the labels, clear of the pins and of
        # each other.
        labels: dict[str, tuple[Rect, Rect, tuple[tuple[str, Rect], ...]]] = {}
        # The pointer counts only over the scene itself: never through a window, popup or modal above it.
        over_scene = (not imgui.is_window_hovered(imgui.HoveredFlags.ANY_WINDOW)
                      and not imgui.is_popup_open("", imgui.PopupFlags.ANY_POPUP))
        self._pointer = tuple(imgui.get_mouse_pos()) if over_scene else None
        opened: _Shown | None = None
        for shown in boxes:
            item = shown.item
            if not (shown.in_view and item.build and item.id in pinned_ids):
                continue
            pin = self._draw_pin(dl, item, shown.corners, shown.color, unit, now, shown.fade)
            labels[item.id] = (pin, _NO_RECT, ())
            # Hovering a pin opens its label (its state, clock and buttons) until the pointer leaves both.
            pointer = self._pointer
            if pointer is not None and (_inside(pin, pointer)
                                        or item.id == open_pin and _inside(self._pin_reach, pointer)):
                opened = shown
        for shown in boxes:
            item, corners, color, fade = shown.item, shown.corners, shown.color, shown.fade
            actions: tuple[tuple[str, Rect], ...] = ()
            if item.id in labels:
                continue
            if not shown.in_view:
                label = close = _NO_RECT
            elif item.build:
                label, close, actions = self._draw_build_label(dl, item, corners, color, unit, now, visuals,
                                                               fade, shown.state)
            elif item.working and row_sizes.get(item.row, 0) > 1:
                if item.row in labelled_rows or item.id != row_heads.get(item.row):
                    # Its row's label is drawn already, on the row's first placeholder.
                    label = close = _NO_RECT
                else:
                    labelled_rows.add(item.row)
                    label, close = self._draw_label(dl, item, corners, color, unit, now, visuals, fade, reduced,
                                                    spots=row_sizes[item.row])
                    self._row_close[item.id] = item.row
            else:
                label, close = self._draw_label(dl, item, corners, color, unit, now, visuals, fade, reduced,
                                                spots=1 + shown.copies)
            labels[item.id] = (label, close, actions)
        for shown in boxes:
            item = shown.item
            label, close, actions = labels[item.id]
            drawn.append(_Drawn(item.id, shown.body, label, close, actions))
            snapshot[item.id] = dict(stage=item.stage, progress=round(item.progress, 3), color=shown.color,
                                     label=label, body=shown.body, moved=item.moved, kind=item.kind,
                                     effect=shown.effect, row=item.row, matrix=shown.matrix, copies=shown.copies,
                                     still=shown.still, build=shown.state,
                                     pin=shown.in_view and item.build and item.id in pinned_ids,
                                     corners=[None if point is None else (round(point[0], 1), round(point[1], 1))
                                              for point in shown.corners])
        self._pin_open, self._pin_reach = "", _NO_RECT
        if opened is not None:
            # Over everything: its box's sizes, clear of the pins and labels, and its label right above its pin,
            # whose buttons and × answer like a label's.
            pin = labels[opened.item.id][0]
            if opened.state != "landed":
                base = opened.color
                self._draw_sizes(dl, opened.item, opened.corners, (base[0], base[1], base[2], base[3] * opened.fade),
                                 unit, opened.state)
            label, close, actions = self._draw_build_label(dl, opened.item, opened.corners, opened.color, unit, now,
                                                           visuals, opened.fade, opened.state,
                                                           anchor=(pin[0] + pin[2] * .5, pin[1]))
            drawn.append(_Drawn(opened.item.id, opened.body, label, close, actions))
            snapshot[opened.item.id]["open"] = label
            self._pin_open = opened.item.id
            self._pin_reach = _union(pin, label, 4. * unit)
        self.drawn = tuple(drawn)
        self.debug_snapshot = snapshot
        if any(item.working for item in items) and not reduced:
            # The effect moves: keep the view redrawing while something generates.
            self.app._tag_host_redraw()

    def _draw_board_marks(self, dl: imgui.DrawList, item: Placeholder, corners: tuple[Point | None, ...],
                          color: tuple[float, float, float, float], unit: float) -> None:
        """A picture's mountain and sun or a clip's sprocket holes and play mark, and the progress line."""
        if any(point is None for point in corners):
            return
        bottom_left, bottom_right, top_right, top_left = corners

        def at(u: float, v: float) -> Point:
            low = (bottom_left[0] + (bottom_right[0] - bottom_left[0]) * u,
                   bottom_left[1] + (bottom_right[1] - bottom_left[1]) * u)
            high = (top_left[0] + (top_right[0] - top_left[0]) * u, top_left[1] + (top_right[1] - top_left[1]) * u)
            return low[0] + (high[0] - low[0]) * v, low[1] + (high[1] - low[1]) * v

        faint = imgui.get_color_u32((color[0], color[1], color[2], color[3] * .4))
        if item.failed or item.stage == "placed":
            return
        if item.kind == "video":
            holes = max(6, round(item.aspect * 6))
            for index in range(holes):
                for v0, v1 in ((.035, .075), (.925, .965)):
                    u0, u1 = (index + .3) / holes, (index + .62) / holes
                    dl.add_convex_poly_filled((at(u0, v0), at(u1, v0), at(u1, v1), at(u0, v1)), faint)
            dl.add_convex_poly_filled((at(.45, .4), at(.45, .62), at(.6, .51)), faint)
        else:
            ridge = (at(.2, .3), at(.4, .56), at(.52, .44), at(.66, .62), at(.82, .3))
            dl.add_polyline(ridge, faint, imgui.DrawFlags.NONE, 1.6 * unit)
            sun = at(.72, .76)
            radius = max(2. * unit, abs(at(.72, .82)[1] - sun[1]))
            dl.add_circle(sun, radius, faint, 16, 1.6 * unit)
        line = .15 if item.kind == "video" else .08
        start, end = at(.08, line), at(.92, line)
        done = at(.08 + .84 * max(0., min(1., item.progress)), line)
        dl.add_line(start, end, imgui.get_color_u32((color[0], color[1], color[2], color[3] * .22)), 3. * unit)
        dl.add_line(start, done, imgui.get_color_u32((color[0], color[1], color[2], color[3] * .95)), 3. * unit)

    def _draw_copy_badge(self, dl: imgui.DrawList, corners: tuple[Point | None, ...],
                         color: tuple[float, float, float, float], unit: float, visuals: dict) -> None:
        """A copy's "Copy" badge at its top left corner: the same result lands here too."""
        bounds = screen_bounds(corners)
        if bounds is None:
            return
        text = _T("Copy", GUIDE_TCTX)
        size = ACTION.px
        width = scene_label_width(text, unit=unit, size=size) + 14. * unit
        height = 22. * unit
        x, y = bounds[0] + 6. * unit, bounds[1] + 6. * unit
        dl.add_rect_filled((x, y), (x + width, y + height), imgui.get_color_u32((color[0], color[1], color[2], .9)),
                           height * .5)
        scene_label(dl, (x, y), (x + width, y + height), text, unit=unit, size=size, color=(1., 1., 1., 1.),
                    align=(.5, .5))

    # ------------------------------------------------------------------ build placeholders

    def _draw_build(self, dl: imgui.DrawList, item: Placeholder, corners: tuple[Point | None, ...],
                    color: tuple[float, float, float, float], unit: float, paced: float, state: str,
                    now: float, *, sizes: bool = True) -> None:
        """A build's box: the floor it stands on, its latest draft's parts, a solid outline with a light running
        round it while its route works, its three size lines (unless ``sizes`` is off: a pinned build), green once it checks them, a red
        × once it stopped, and a solid outline where a landed result stands while it fades."""
        if state == "landed":
            draw_outline(dl, corners, color, unit=unit, edge_alpha=.9)
            return
        alpha = color[3]
        draw_floor_grid(dl, corners, item.dims, (color[0], color[1], color[2], .16 * alpha), unit=unit)
        flash = part_flash(item, now)
        for low, high in item.parts:
            part = part_corners(corners, item.dims, low, high)
            if part is not None:
                draw_part_ghost(dl, part, color, flash=flash, unit=unit)
        if state == "dead":
            bounds = screen_bounds(corners)
            if bounds is not None:
                cx, cy = (bounds[0] + bounds[2]) * .5, (bounds[1] + bounds[3]) * .5
                reach = 9. * unit
                ink = imgui.get_color_u32((BAD[0], BAD[1], BAD[2], alpha))
                dl.add_line((cx - reach, cy - reach), (cx + reach, cy + reach), ink, 2.2 * unit)
                dl.add_line((cx - reach, cy + reach), (cx + reach, cy - reach), ink, 2.2 * unit)
        draw_build_outline(dl, corners, color, unit=unit, head=comet_head(paced, state in ACTIVE_BUILD_STATES))
        draw_corner_crosses(dl, corners, color, unit=unit)
        if sizes:
            self._draw_sizes(dl, item, corners, color, unit, state)

    def _draw_sizes(self, dl: imgui.DrawList, item: Placeholder, corners: tuple[Point | None, ...],
                    color: tuple[float, float, float, float], unit: float, state: str) -> None:
        """A build's three size lines, each number on a plate where it fits; green with ✓ once the build checks
        them."""
        lines = dimension_lines(corners, item.dims, checked=state == "checking")
        if not lines:
            return
        alpha = color[3]
        size = CAPTION.px
        height = 20. * unit
        taken = [(x, y, x + w, y + h) for x, y, w, h in self._labels] + self._plates
        shown: list[DimensionLine] = []
        plates: list[tuple[str, Bounds, bool]] = []
        for line in lines:
            caption = line.label + (" ✓" if line.ok else "")
            width = scene_label_width(caption, unit=unit, size=size) + 10. * unit
            middle = ((line.a[0] + line.b[0]) * .5, (line.a[1] + line.b[1]) * .5)
            plate = (middle[0] - width * .5, middle[1] - height * .5, middle[0] + width * .5, middle[1] + height * .5)
            # A size shows only where its number fits: along a line at least half the number's width, clear of the
            # numbers, labels and pins already drawn. A small or far box, or one beside another, shows fewer.
            if math.dist(line.a, line.b) < width * .5 or any(_overlaps(plate, other) for other in taken):
                continue
            taken.append(plate)
            self._plates.append(plate)
            shown.append(line)
            plates.append((caption, plate, line.ok))
        draw_dimensions(dl, tuple(shown), unit=unit, alpha=alpha)
        fill = imgui.get_color_u32((_DIM_PLATE[0], _DIM_PLATE[1], _DIM_PLATE[2], .88 * alpha))
        for caption, (x0, y0, x1, y1), ok in plates:
            # A checked size reads green with its line; otherwise in the build's color.
            ink = (GOOD[0], GOOD[1], GOOD[2], alpha) if ok else (color[0], color[1], color[2], alpha)
            dl.add_rect_filled((x0, y0), (x1, y1), fill, 5. * unit)
            scene_label(dl, (x0, y0), (x1, y1), caption, unit=unit, size=size, color=ink, align=(.5, .5))

    def _draw_beat_dot(self, dl: imgui.DrawList, centre: Point, radius: float, item: Placeholder,
                       color: tuple[float, float, float, float], unit: float, now: float, alpha: float) -> None:
        """A build's sign of life on its label: a dot that swells with each beat, stands still while it waits,
        turns hollow once the work went quiet, and dims once it stopped."""
        style = beat_style(build_state(item, now))
        if not style:
            return
        ink = imgui.get_color_u32((color[0], color[1], color[2], alpha))
        if style == "hollow":
            dl.add_circle(centre, radius, ink, 16, 1.6 * unit)
        elif style == "dead":
            dl.add_circle_filled(centre, radius * .8,
                                 imgui.get_color_u32((color[0], color[1], color[2], .45 * alpha)), 16)
        else:
            swell = beat_scale("pulse", now - item.beat)
            dl.add_circle_filled(centre, radius * (1. + .7 * swell), ink, 16)

    def _draw_build_label(self, dl: imgui.DrawList, item: Placeholder, corners: tuple[Point | None, ...],
                          color: tuple[float, float, float, float], unit: float, now: float, visuals: dict,
                          fade: float, state: str, *,
                          anchor: Point | None = None) -> tuple[Rect, Rect, tuple[tuple[str, Rect], ...]]:
        """A build's label: its name and state (and while it works the clock), a beat dot in place of the spinner,
        the buttons its state offers (confirm the approval it waits for, stop a quiet one, retry or remove a stopped
        one) and, until it stops or lands, its ×. ``anchor`` stands a pin's label (opened by hovering the pin) right
        above the pin, over everything, without moving other labels."""
        opened = anchor is not None
        if anchor is None:
            anchor = top_center(corners) or (screen_bounds(corners) or (0., 0., 0., 0.))[:2]
        text = label_text(item, now, lambda message: _T(message, GUIDE_TCTX))
        size = ACTION.px
        alpha = fade
        text_width = scene_label_width(text, unit=unit, size=size)
        dot = 18. * unit
        words = [(action.key, _T(action.text, GUIDE_TCTX)) for action in state_actions(state)]
        pills = [(key, word, scene_label_width(word, unit=unit, size=size) + 16. * unit) for key, word in words]
        pills_width = sum(pill_width + 6. * unit for _key, _word, pill_width in pills)
        close_width = scene_label_width("×", unit=unit, size=size) + 12. * unit if shows_close(state) else 0.
        height = 28. * unit
        width = 12. * unit + dot + text_width + 8. * unit + pills_width + close_width
        x, y = anchor[0] - width * .5, anchor[1] - 10. * unit - height
        # Kept inside the scene's free area, so a placeholder near the side panels keeps its whole label.
        safe = get_scene_content_rect(self.app)
        x = max(safe.x_min + 4. * unit, min(x, safe.x_max - width - 4. * unit))
        y = max(safe.y_min + 4. * unit, min(y, safe.y_max - height - 4. * unit))
        start_y = y
        for _attempt in range(0 if opened else 8):
            hit = next((rect for rect in self._labels if x < rect[0] + rect[2] and x + width > rect[0]
                        and y < rect[1] + rect[3] + 4. * unit and y + height + 4. * unit > rect[1]), None)
            if hit is None:
                break
            above = hit[1] - height - 6. * unit
            y = above if above >= safe.y_min + 4. * unit else hit[1] + hit[3] + 6. * unit
        if not opened:
            self._labels.append((x, y, width, height))
        if abs(y - start_y) > 1.:
            tip = (min(max(anchor[0], x + 10. * unit), x + width - 10. * unit), y + height if y < anchor[1] else y)
            dl.add_line(tip, anchor, imgui.get_color_u32((color[0], color[1], color[2], .7 * alpha)), 1.2 * unit)
        plate = visuals["outer"]
        # A pin's label opened over everything stands on a solid plate: nothing beneath shows through.
        dl.add_rect_filled((x, y), (x + width, y + height),
                           imgui.get_color_u32((plate[0], plate[1], plate[2], (1. if opened else .92) * alpha)),
                           8. * unit)
        dl.add_rect((x, y), (x + width, y + height), imgui.get_color_u32((color[0], color[1], color[2], .9 * alpha)),
                    8. * unit, thickness=1.2 * unit)
        left = x + 10. * unit
        self._draw_beat_dot(dl, (left + 6. * unit, y + height * .5), 5. * unit, item, color, unit, now, alpha)
        left += dot
        ink = visuals["text"]
        scene_label(dl, (left, y), (left + text_width + 2. * unit, y + height), text, unit=unit, size=size,
                    color=(ink[0], ink[1], ink[2], ink[3] * alpha))
        left += text_width + 8. * unit
        pointer = self._pointer
        rects: list[tuple[str, Rect]] = []
        for key, word, pill_width in pills:
            rect = (left, y + 3. * unit, pill_width, height - 6. * unit)
            fill = .22 if pointer is not None and _inside(rect, pointer) else .14
            dl.add_rect_filled((rect[0], rect[1]), (rect[0] + rect[2], rect[1] + rect[3]),
                               imgui.get_color_u32((color[0], color[1], color[2], fill * alpha)), 6. * unit)
            dl.add_rect((rect[0], rect[1]), (rect[0] + rect[2], rect[1] + rect[3]),
                        imgui.get_color_u32((color[0], color[1], color[2], .8 * alpha)), 6. * unit,
                        thickness=1. * unit)
            scene_label(dl, (rect[0], rect[1]), (rect[0] + rect[2], rect[1] + rect[3]), word, unit=unit,
                        size=size, color=(color[0], color[1], color[2], alpha), align=(.5, .5))
            rects.append((key, rect))
            left += pill_width + 6. * unit
        close = (0., 0., 0., 0.)
        if close_width:
            close = (x + width - close_width - 4. * unit, y + 3. * unit, close_width, height - 6. * unit)
            if pointer is not None and _inside(close, pointer):
                dl.add_rect_filled((close[0], close[1]), (close[0] + close[2], close[1] + close[3]),
                                   imgui.get_color_u32((1., 1., 1., .12)), 6. * unit)
            scene_label(dl, (close[0], close[1]), (close[0] + close[2], close[1] + close[3]), "×", unit=unit,
                        size=size, color=visuals["muted"], align=(.5, .5))
        return (x, y, width, height), close, tuple(rects)

    def _draw_pin(self, dl: imgui.DrawList, item: Placeholder, corners: tuple[Point | None, ...],
                  base: tuple[float, float, float, float], unit: float, now: float, fade: float) -> Rect:
        """Many builds at once: a small pin above each rather than a label; its icon names the route, its dot how it
        goes and a ring how far it has come. A click on it selects its placeholder."""
        anchor = top_center(corners) or (screen_bounds(corners) or (0., 0., 0., 0.))[:2]
        style = pin_style(item, now, base)
        alpha = fade * (.55 if style.dim else 1.)
        centre = (anchor[0], anchor[1] - 16. * unit)
        radius = 12. * unit
        dl.add_circle_filled(centre, radius,
                             imgui.get_color_u32((_PIN_PLATE[0], _PIN_PLATE[1], _PIN_PLATE[2], _PIN_PLATE[3] * fade)),
                             24)
        dl.add_circle(centre, radius, imgui.get_color_u32((style.color[0], style.color[1], style.color[2],
                                                           .95 * alpha)), 24, 1.4 * unit)
        if style.ring:
            dl.path_clear()
            dl.path_arc_to(centre, radius + 3. * unit, -math.pi * .5,
                           -math.pi * .5 + math.pi * 2. * max(.01, style.progress), 24)
            dl.path_stroke(imgui.get_color_u32((style.color[0], style.color[1], style.color[2], alpha)),
                           imgui.DrawFlags.NONE, 2. * unit)
        texture = TexturePool.get_tex_id(material_icon(route_icon(item)))
        if texture:
            side = 13. * unit
            dl.add_image(texture, (centre[0] - side * .5, centre[1] - side * .5),
                         (centre[0] + side * .5, centre[1] + side * .5), (0., 0.), (1., 1.),
                         col=imgui.get_color_u32((style.color[0], style.color[1], style.color[2], alpha)))
        if style.dot:
            dot_color = {"colour": style.color, "white": (1., 1., 1., 1.), "warn": WARN, "bad": BAD}[style.dot]
            swell = beat_scale("pulse", now - item.beat) if style.pulse else 0.
            spot = (centre[0] + radius * .72, centre[1] - radius * .72)
            dl.add_circle_filled(spot, 4.4 * unit * (1. + swell),
                                 imgui.get_color_u32((_PIN_PLATE[0], _PIN_PLATE[1], _PIN_PLATE[2], .9 * fade)), 16)
            dl.add_circle_filled(spot, 3. * unit * (1. + swell),
                                 imgui.get_color_u32((dot_color[0], dot_color[1], dot_color[2], alpha)), 16)
        rect = (centre[0] - radius, centre[1] - radius, radius * 2., radius * 2.)
        self._labels.append(rect)
        return rect

    def _draw_label(self, dl: imgui.DrawList, item: Placeholder, corners: tuple[Point | None, ...],
                    color: tuple[float, float, float, float], unit: float, now: float, visuals: dict,
                    fade: float, reduced: bool, *, spots: int = 1) -> tuple[Rect, Rect]:
        anchor = top_center(corners) or (screen_bounds(corners) or (0., 0., 0., 0.))[:2]
        text = _stage_text(item, now)
        if spots > 1:
            # It lands in several places: its copies.
            text += f" · ×{spots}"
        who = item.actor_name or (_T("You", GUIDE_TCTX) if not item.actor else "")
        close_text = _T("Remove", GUIDE_TCTX) if item.failed else "×"
        # The label holds an action (×, Remove): decision text, at least ACTION size.
        size = ACTION.px
        who_width = scene_label_width(who, unit=unit, size=size) + 8. * unit if who else 0.
        text_width = scene_label_width(text, unit=unit, size=size)
        close_width = scene_label_width(close_text, unit=unit, size=size) + 12. * unit
        spinner = 0. if item.failed or item.stage == "placed" else 18. * unit
        height = 28. * unit
        width = 12. * unit + spinner + who_width + text_width + 8. * unit + close_width
        x, y = anchor[0] - width * .5, anchor[1] - 10. * unit - height
        # Kept inside the scene's free area, so a placeholder near the side panels keeps its whole label.
        safe = get_scene_content_rect(self.app)
        x = max(safe.x_min + 4. * unit, min(x, safe.x_max - width - 4. * unit))
        y = max(safe.y_min + 4. * unit, min(y, safe.y_max - height - 4. * unit))
        # Placeholders standing close together: a label that would cover another moves up above it (or below,
        # at the top of the view), with a line back to its placeholder.
        start_y = y
        for _attempt in range(8):
            hit = next((rect for rect in self._labels if x < rect[0] + rect[2] and x + width > rect[0]
                        and y < rect[1] + rect[3] + 4. * unit and y + height + 4. * unit > rect[1]), None)
            if hit is None:
                break
            above = hit[1] - height - 6. * unit
            y = above if above >= safe.y_min + 4. * unit else hit[1] + hit[3] + 6. * unit
        self._labels.append((x, y, width, height))
        alpha = fade
        if abs(y - start_y) > 1.:
            tip = (min(max(anchor[0], x + 10. * unit), x + width - 10. * unit), y + height if y < anchor[1] else y)
            dl.add_line(tip, anchor, imgui.get_color_u32((color[0], color[1], color[2], .7 * alpha)), 1.2 * unit)
        plate = visuals["outer"]
        dl.add_rect_filled((x, y), (x + width, y + height),
                           imgui.get_color_u32((plate[0], plate[1], plate[2], .92 * alpha)), 8. * unit)
        dl.add_rect((x, y), (x + width, y + height), imgui.get_color_u32((color[0], color[1], color[2], .9 * alpha)),
                    8. * unit, thickness=1.2 * unit)
        left = x + 10. * unit
        if spinner:
            if reduced:
                dl.add_circle((left + 6. * unit, y + height * .5), 6. * unit,
                              imgui.get_color_u32((color[0], color[1], color[2], alpha)), 16, 2. * unit)
            else:
                draw_spinner(dl, (left + 6. * unit, y + height * .5), 6. * unit, color, now, unit=unit)
            left += spinner
        if who:
            scene_label(dl, (left, y), (left + who_width, y + height), who, unit=unit, size=size,
                        color=(color[0], color[1], color[2], alpha))
            left += who_width
        ink = visuals["text"]
        scene_label(dl, (left, y), (left + text_width + 2. * unit, y + height), text, unit=unit, size=size,
                    color=(ink[0], ink[1], ink[2], ink[3] * alpha))
        close_x = x + width - close_width - 4. * unit
        close = (close_x, y + 3. * unit, close_width, height - 6. * unit)
        hovered = _inside(close, tuple(imgui.get_mouse_pos()))
        if hovered:
            dl.add_rect_filled((close[0], close[1]), (close[0] + close[2], close[1] + close[3]),
                               imgui.get_color_u32((1., 1., 1., .12)), 6. * unit)
        scene_label(dl, (close[0], close[1]), (close[0] + close[2], close[1] + close[3]), close_text, unit=unit,
                    size=size, color=visuals["muted"] if not item.failed else (1., .8, .8, 1.), align=(.5, .5))
        return (x, y, width, height), close

    # ------------------------------------------------------------------ the view new placeholders face

    def _publish_view(self) -> None:
        """Where the view looks, so a placeholder made on a worker thread appears in front of the user."""
        context = self.app.context
        view = context.region_data
        if view is None:
            return
        try:
            rotation = view.view_rotation
            forward = rotation @ Vector((0., 0., -1.))
            right = rotation @ Vector((1., 0., 0.))
            centre = Vector(view.view_location)
            # The view's centre on the ground (the floor at z = 0) when the view looks down onto it.
            if forward.z < -1e-3:
                eye = centre - forward * view.view_distance
                distance = -eye.z / forward.z
                if distance > 0:
                    ground = eye + forward * distance
                    if (ground - centre).length < view.view_distance * 2.:
                        centre = ground
            flat = Vector((right.x, right.y, 0.))
            right = flat.normalized() if flat.length > 1e-6 else Vector((1., 0., 0.))
            board = is_board_view(view)
            # In board mode the row stands on the front plane around the view's centre; in 3D on the ground.
            height = float(centre.z) if board else float(min(centre.z, 0.) if forward.z < 0 else 0.)
            VIEW.set(ViewAnchor((float(centre.x), float(centre.y), height), float(view.view_distance),
                                (float(forward.x), float(forward.y), float(forward.z)),
                                (float(right.x), float(right.y), 0.), board))
        except (AttributeError, ReferenceError, ValueError):
            return

    # ------------------------------------------------------------------ following tasks, landing results

    def tick(self) -> None:
        """On the Studio TIMER: keep the placeholder objects and the registry together, read each tracked task's
        progress and outcome, and land finished results."""
        # The scene's own generation drafts ask for placeholders by task (generation_placeholders.request_for_task).
        _place(list(take_requests()))
        context = self.app.context
        # A drag holds its objects until the release: placeholder objects are removed and results land after it,
        # where the placeholder was dropped.
        dragging = transform_drag_running(context.window_manager)
        if context.mode == "OBJECT":
            next_frame()
            if not dragging:
                try:
                    PROXIES.sync(context, _task_alive)
                except (RuntimeError, ReferenceError, ValueError) as error:
                    logger.warning("The generation placeholder objects could not be kept: %s", error)
        now = monotonic()
        if now - self._beaten >= 1.:
            self._beaten = now
            self._beat_builds(now)
        if now - self._followed < _FOLLOW_SECONDS:
            return
        self._followed = now
        tracked = PLACEHOLDERS.tracked()
        if not tracked:
            return
        history = StudioHistory.get_instance()
        for item in tracked:
            if item.waiting_to_land:
                if not dragging:
                    self._land(item)
                continue
            record = history.find_by_task_id(item.task_id)
            if record is None:
                continue
            if record.status == StudioHistoryItem.STATUS_SUCCESS:
                result = _result_file(record, item.kind)
                if not result:
                    # Outputs are written just after the status; a moment later a success without one is final.
                    if item.task_id in self._settling:
                        PLACEHOLDERS.finish(item.task_id, error="The result could not be found")
                        self._settling.pop(item.task_id, None)
                    else:
                        self._settling[item.task_id] = ("", -1)
                    continue
                if not self._settled(item.task_id, result):
                    continue
                PLACEHOLDERS.finish(item.task_id, result=result)
                landed = PLACEHOLDERS.get(item.id)
                if landed is not None and landed.waiting_to_land and not dragging:
                    self._land(landed)
            elif record.status == StudioHistoryItem.STATUS_FAILED:
                PLACEHOLDERS.finish(item.task_id, error=record.error_message or "failed")
            elif record.status == StudioHistoryItem.STATUS_CANCELLED:
                PLACEHOLDERS.finish(item.task_id)
            else:
                PLACEHOLDERS.progress(item.task_id, self._task_progress(record))

    def _beat_builds(self, now: float) -> None:
        """A build whose conversation still runs gets a sign of life once a second; one that gave none for
        QUIET_SECONDS reads quiet (core/generation_placeholders.beat_writing)."""
        if not any(item.build and item.status in {"planning", "writing", "quiet"} and item.ended < 0
                   for item in PLACEHOLDERS.all()):
            return
        service = self.app.agent_panel.service
        roots: set[str] = set()
        for session_id in service.running_session_ids():
            session = service.get_session(session_id)
            if session is not None:
                roots.add(session.root_session_id or session.id)
        if roots:
            beat_writing(roots, now)

    def _settled(self, task_id: str, path: str) -> bool:
        """Whether a result file is complete: it exists and its size held still since the last read."""
        try:
            size = Path(path).stat().st_size
        except OSError:
            return False
        previous = self._settling.get(task_id)
        self._settling[task_id] = (path, size)
        if previous is None or previous != (path, size) or size <= 0:
            return False
        self._settling.pop(task_id, None)
        return True

    @staticmethod
    def _task_progress(record: StudioHistoryItem) -> float:
        return task_progress(record)

    def _land(self, item: Placeholder) -> None:
        context = self.app.context
        if not PLACEHOLDERS.same_file(item.id):
            PLACEHOLDERS.finish(item.task_id, error="Another Blender file was opened, so the result stays in the "
                                                    "generation history")
            return
        if context.mode != "OBJECT":
            # A result lands in Object Mode; it waits while the user edits.
            return
        proxy = PROXIES.find(item.id)
        copies = tuple(PROXIES.copies(item.id))
        if proxy is not None:
            # Where its object stands now: its place, turn, size and board layer.
            item = replace(item, matrix=flat(proxy.matrix_world))
        try:
            with context.temp_override(window=context.window, area=context.area, region=context.region):
                # The same result lands at each copy too: a full copy or an instance, as BAS Transform duplicates.
                objects = land(context, item, proxy, copies, linked=duplicate_mode(context) == "INSTANCE",
                               provider_front=_provider_front(item.task_id),
                               weld=_model_material_result(item.task_id))
        except (LandingError, RuntimeError, OSError, ValueError) as error:
            logger.warning("A generated result could not land in its placeholder: %s", error)
            PLACEHOLDERS.finish(item.task_id, error=str(error))
            return
        PLACEHOLDERS.landed(item.id, objects)
        # The result replaces its placeholder object in one undo step.
        PROXIES.remove(item.id)
        bpy.ops.ed.undo_push(message="Generated result placed")
        self.app._tag_host_redraw()

    # ------------------------------------------------------------------ events

    def handle_event(self, event: bpy.types.Event, *, ui_blocked: bool) -> bool:
        """A press on a placeholder's × closes it; a press on its label selects its object (as a click on the
        object does). The object itself takes BAS Transform's moves, turns and scaling like any object."""
        if event.type == "LEFTMOUSE" and event.value in {"RELEASE", "CLICK"} and self._label_press:
            # The label owns its whole click: Blender's click select would deselect it in the empty view.
            self._select(self._label_press[0], extend=self._label_press[1])
            if event.value == "CLICK":
                self._label_press = None
            return True
        if not self.drawn or event.type != "LEFTMOUSE" or event.value != "PRESS" or ui_blocked:
            return False
        self._label_press = None
        point = self.app.event_imgui_mouse_position(event)
        if point is None:
            return False
        for item in reversed(self.drawn):
            if _inside(item.close, point):
                if transform_drag_running(self.app.context.window_manager):
                    # Its object may be the one being dragged; the × answers once the drag ends.
                    return True
                row = self._row_close.get(item.id)
                closing = ([other.id for other in PLACEHOLDERS.all() if other.working and other.row == row]
                           if row else [item.id])
                for identifier in closing:
                    PLACEHOLDERS.drop(identifier)
                    PROXIES.remove(identifier)
                bpy.ops.ed.undo_push(message="Generation placeholder closed")
                return True
        for item in reversed(self.drawn):
            for key, rect in item.actions:
                if not _inside(rect, point):
                    continue
                if key == "remove":
                    # A stopped build's Remove drops its placeholder here (core keeps "remove" out of the actions).
                    if transform_drag_running(self.app.context.window_manager):
                        return True
                    PLACEHOLDERS.drop(item.id)
                    PROXIES.remove(item.id)
                    bpy.ops.ed.undo_push(message="Generation placeholder removed")
                    return True
                placeholder = PLACEHOLDERS.get(item.id)
                action = BUILD_ACTIONS.get(key)
                if placeholder is not None and action is not None:
                    action(placeholder)
                return True
        for item in reversed(self.drawn):
            if _inside(item.label, point):
                self._label_press = (item.id, bool(event.shift))
                self._select(item.id, extend=event.shift)
                return True
        return False

    def _select(self, identifier: str, *, extend: bool) -> None:
        """Select the placeholder's objects, its copies too; the original is the active one. A material's label
        selects the object it goes onto."""
        item = PLACEHOLDERS.get(identifier)
        attached = item is not None and item.attached
        obj = (target_of(self.app.context, item) if item is not None and attached else
               None if attached else PROXIES.find(identifier))
        view_layer = self.app.context.view_layer
        if obj is None or view_layer is None or obj.name not in view_layer.objects:
            return
        objects = [obj, *(copy for copy in (() if attached else PROXIES.copies(identifier))
                          if copy.name in view_layer.objects)]
        if not extend:
            for other in tuple(view_layer.objects.selected):
                if other not in objects:
                    other.select_set(False)
        for each in objects:
            each.select_set(True)
        view_layer.objects.active = obj
        self.app._tag_host_redraw()

    def hit_test(self, point: Point | None) -> bool:
        """Only the labels belong to the overlay: the placeholder itself is an object the view's tools pick."""
        return point is not None and any(_inside(item.label, point) for item in self.drawn)


def _task_alive(task_id: str) -> bool:
    """Whether a saved placeholder object's task still runs or succeeded (its result can still land)."""
    record = StudioHistory.get_instance().find_by_task_id(task_id)
    return record is not None and record.status not in {StudioHistoryItem.STATUS_FAILED,
                                                        StudioHistoryItem.STATUS_CANCELLED}


__all__ = ["GenerationPlaceholderView", "MANUAL_OWNER", "place_for_tasks", "target_of", "task_progress"]

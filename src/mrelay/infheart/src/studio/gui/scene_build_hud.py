"""The scene build HUD (W15): one line in the scene's top-left corner while a scene build works.

The line counts what landed of everything the build makes, then per route (Forma, generation, background Blender),
the blockouts kept and the time; where the line would not fit, only the landed count and the time stay and the
full breakdown moves into the hover card. Its buttons open the object list (grouped by state), put the whole build
back to its blockouts in one Undo step and stop it. A finished build's line stays for ``HUD_LINGER_SECONDS`` and
can be closed sooner. Every slot's own state is drawn on its placeholder in the scene, not here.

Draw code: the counts are read once per registry revision, the line's words once per second.
"""
from __future__ import annotations

import time
from typing import TYPE_CHECKING

from slimgui import imgui

from ..refinement.scene_build import BUILDS, BuildCounts, BuildSlot, SceneBuild
from ..refinement.slot_landing import stop_build
from .display_scale import ui_unit
from .scene_surfaces import draw_framed_surface, scene_button, scene_button_width, scene_label, scene_label_width
from .scene_surfaces import surface_visuals
from .tooltip import request_item_tooltip
from .typography import ACTION, NOTE
from .widgets import mouse_hovering_rect
from .window_bounds import get_scene_content_rect
from ...i18n import _T
from ...i18n.translations.scene_build import CONTEXT as SCENE_BUILD_TCTX
from ...logger import logger

if TYPE_CHECKING:
    from ..panels.app import AIStudio

Rect = tuple[tuple[float, float], tuple[float, float]]
Box = tuple[float, float, float, float]

_FLAGS = (
    imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_SCROLLBAR
    | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_NAV
    | imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS | imgui.WindowFlags.NO_BACKGROUND
)
_LIST_FLAGS = (
    imgui.WindowFlags.NO_DECORATION | imgui.WindowFlags.NO_SAVED_SETTINGS
    | imgui.WindowFlags.NO_MOVE | imgui.WindowFlags.NO_FOCUS_ON_APPEARING | imgui.WindowFlags.NO_NAV
    | imgui.WindowFlags.NO_BRING_TO_FRONT_ON_FOCUS | imgui.WindowFlags.NO_BACKGROUND
)
_BAR = 44.0
_BUTTON = 32.0
_PAD = 12.0
_GAP = 6.0
_MARGIN = 12.0
_ROW = 30.0
_LIST_WIDTH = 420.0
_LIST_ROWS = 12
# The order routes are listed in (the confirmation card too), the generated (priced) one first.
ROUTE_ORDER = ("generate", "forma", "blender", "keep")
ROUTE_LABELS = {
    "generate": "Generate",
    "forma": "Forma",
    "blender": "Background Blender",
    "keep": "Keep blockout",
}
_HEADS = {
    "running": "Scene build",
    "done": "Scene build done",
    "stopped": "Scene build stopped",
    "reverted": "Scene build undone",
}
# A slot's note codes (refinement/slot_landing.py) and their words; any other note's first line is a message id.
_NOTES = {
    "rebuilt": "Rebuilt at the real size",
    "rebuilding": "Rebuilding at the real size",
    "rebuild_failed": "Could not rebuild at the real size; the Agent can fix it",
}
# The list's groups in order: (key, the slot states it holds, its title). Kept blockouts have their own group.
_GROUPS = (
    ("working", ("writing", "running", "landing"), "Building"),
    ("pending", ("pending",), "Waiting"),
    ("failed", ("failed",), "Failed"),
    ("stopped", ("stopped",), "Stopped"),
    ("landed", ("landed",), "Landed"),
)


def route_label(route: str) -> str:
    """A route's name in the build's own words ("Generate" or "Keep" mean other things elsewhere in the Studio)."""
    return _T(ROUTE_LABELS.get(route, route), SCENE_BUILD_TCTX)


def clock(seconds: float) -> str:
    """m:ss, or h:mm:ss past an hour."""
    whole = max(0, int(seconds))
    hours, rest = divmod(whole, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def build_line(build: SceneBuild, counts: BuildCounts, seconds: float, *, compact: bool = False) -> str:
    """The HUD's one line; ``compact`` keeps only the landed count and the time."""
    parts = [_T(_HEADS.get(build.state, _HEADS["running"]), SCENE_BUILD_TCTX),
             _T("Landed {landed}/{total}", SCENE_BUILD_TCTX).format(landed=counts.landed, total=counts.total)]
    if not compact:
        parts += route_parts(counts)
    parts.append(clock(seconds))
    return " · ".join(parts)


def route_parts(counts: BuildCounts) -> list[str]:
    """Per route landed/total (routes the build does not use are left out), kept and unfinished blockouts."""
    parts = [f"{route_label(route)} {landed}/{total}" for route, (landed, total) in
             (("forma", counts.forma), ("generate", counts.generate), ("blender", counts.blender)) if total]
    if counts.kept:
        parts.append(_T("Kept {count}", SCENE_BUILD_TCTX).format(count=counts.kept))
    if counts.failed:
        parts.append(_T("Unfinished {count}", SCENE_BUILD_TCTX).format(count=counts.failed))
    return parts


def build_hint(build: SceneBuild, counts: BuildCounts) -> str:
    """The line's hover card: one item per line."""
    lines = route_parts(counts)
    if build.credits > 0:
        lines.append(_T("Credits spent: {credits}", SCENE_BUILD_TCTX).format(credits=f"{build.credits:g}"))
    if build.writers:
        lines.append(_T("Heroes: {count}", SCENE_BUILD_TCTX).format(count=len(build.writers)))
    return "\n".join(lines)


def list_groups(build: SceneBuild) -> list[tuple[str, list[BuildSlot]]]:
    """The object list: (title, slots) per state, kept blockouts last; empty groups are left out."""
    slots = tuple(build.slots.values())
    groups = []
    for _key, states, title in _GROUPS:
        members = [slot for slot in slots if slot.builds and slot.state in states]
        if members:
            groups.append((_T(title, SCENE_BUILD_TCTX), members))
    kept = [slot for slot in slots if not slot.builds]
    if kept:
        groups.append((route_label("keep"), kept))
    return groups


def revertible(build: SceneBuild) -> bool:
    """Whether "Undo build" has anything to put back: a slot that took a model, in a build not undone yet."""
    return build.state != "reverted" and any(slot.version_id for slot in build.slots.values())


def drop_below(box: Box, obstacles: list[Box], *, gap: float, bottom: float) -> Box:
    """Move ``box`` (x0, y0, x1, y1) down until no obstacle overlaps it; keep it if it would leave the bottom."""
    x0, y0, x1, y1 = box
    height = y1 - y0
    for _attempt in range(len(obstacles) + 1):
        hits = [o for o in obstacles if o[0] < x1 and o[2] > x0 and o[1] < y1 and o[3] > y0]
        if not hits:
            return x0, y0, x1, y1
        y0 = max(o[3] for o in hits) + gap
        y1 = y0 + height
        if y1 > bottom:
            return box
    return box


def _shown() -> SceneBuild | None:
    """The newest build the HUD shows (running, or finished and not closed)."""
    return next((build for build in reversed(BUILDS.visible()) if not build.collapsed), None)


class SceneBuildHud:
    """The scene build's line and its object list; only its own rectangles take input."""

    def __init__(self, app: "AIStudio") -> None:
        self.app = app
        self._rect: Rect | None = None
        self._list_rect: Rect | None = None
        # The build whose object list is open ("" when closed).
        self._open = ""
        # (build id, registry revision) -> counts; (build id, revision, second, compact) -> (line, hint).
        self._counts_key: tuple[str, int] = ("", -1)
        self._counts: BuildCounts | None = None
        self._words_key: tuple[str, int, int, bool] = ("", -1, -1, False)
        self._words: tuple[str, str] = ("", "")
        # This frame's geometry, read by native acceptance probes.
        self.button_rects: dict[str, Rect] = {}

    def close(self) -> None:
        self._rect = self._list_rect = None
        self._open = ""
        self.button_rects = {}

    @property
    def window_rect(self) -> tuple[float, float, float, float] | None:
        """The card and its open list as one (x, y, width, height) box for overlays to avoid."""
        rect = self._rect
        if rect is None:
            return None
        (x0, y0), (x1, y1) = rect
        if self._list_rect is not None:
            (lx0, ly0), (lx1, ly1) = self._list_rect
            x0, y0, x1, y1 = min(x0, lx0), min(y0, ly0), max(x1, lx1), max(y1, ly1)
        return (x0, y0, x1 - x0, y1 - y0)

    def hit_test(self, position: tuple[float, float]) -> bool:
        return any(rect is not None and rect[0][0] <= position[0] < rect[1][0] and rect[0][1] <= position[1] < rect[1][1]
                   for rect in (self._rect, self._list_rect))

    def _obstacles(self) -> list[Box]:
        """What already stands at the top of the scene: the activity island and the role command bar."""
        boxes: list[Box] = []
        island = self.app.__dict__.get("activity_island")
        rect = island.header_rect if island is not None else None
        if rect is not None and rect[2] > 0 and rect[3] > 0:
            boxes.append((rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]))
        role_bar = self.app.__dict__.get("role_command_bar")
        rect = role_bar.window_rect if role_bar is not None else None
        if rect is not None and rect[2] > 0 and rect[3] > 0:
            boxes.append((rect[0], rect[1], rect[0] + rect[2], rect[1] + rect[3]))
        return boxes

    def _read(self, build: SceneBuild, compact: bool) -> tuple[BuildCounts, str, str]:
        revision = BUILDS.revision
        if self._counts is None or self._counts_key != (build.id, revision):
            self._counts = BUILDS.counts(build)
            self._counts_key = (build.id, revision)
        end = build.ended if build.ended >= 0 else time.monotonic()
        seconds = max(0., end - build.started)
        key = (build.id, revision, int(seconds), compact)
        if key != self._words_key:
            self._words = (build_line(build, self._counts, seconds, compact=compact), build_hint(build, self._counts))
            self._words_key = key
        return self._counts, self._words[0], self._words[1]

    def draw(self) -> None:
        self._rect = self._list_rect = None
        self.button_rects = {}
        build = _shown()
        if build is None:
            self._open = ""
            return
        app = self.app
        unit = ui_unit(app.screen_scale)
        safe = get_scene_content_rect(app)
        text, action = NOTE.px, ACTION.px
        buttons = self._buttons(build)
        widths = [scene_button_width(label, unit=unit, label_size=action) if label else _BUTTON * unit
                  for _key, label, _enabled in buttons]
        controls = sum(widths) + _GAP * unit * max(0, len(widths) - 1)
        room = safe.width - 2 * _MARGIN * unit
        line_room = room - controls - 3 * _PAD * unit
        _counts, line, hint = self._read(build, compact=False)
        if scene_label_width(line, unit=unit, size=text) > line_room:
            _counts, line, hint = self._read(build, compact=True)
        line_width = min(max(1.0, line_room), scene_label_width(line, unit=unit, size=text))
        width = min(room, line_width + controls + 3 * _PAD * unit)
        left, top = safe.x_min + _MARGIN * unit, safe.y_min + _MARGIN * unit
        box = drop_below((left, top, left + width, top + _BAR * unit), self._obstacles(), gap=8 * unit,
                         bottom=safe.y_max)
        lo, hi = (box[0], box[1]), (box[2], box[3])
        clicked = self._draw_bar(build, lo, hi, unit, line, hint, buttons, widths, line_width)
        self._rect = (lo, hi)
        if self._open == build.id:
            self._list_rect = self._draw_list(build, (lo[0], hi[1] + _GAP * unit), unit, safe.y_max)
        if clicked:
            self._act(build, clicked)

    @staticmethod
    def _buttons(build: SceneBuild) -> list[tuple[str, str, bool]]:
        """(key, label, enabled); a close button (no label) only once the build ended."""
        buttons = [("list", _T("List", SCENE_BUILD_TCTX), True),
                   ("revert", _T("Undo build", SCENE_BUILD_TCTX), revertible(build))]
        if build.running:
            buttons.append(("stop", _T("Stop", SCENE_BUILD_TCTX), True))
        else:
            buttons.append(("close", "", True))
        return buttons

    def _draw_bar(self, build: SceneBuild, lo: tuple[float, float], hi: tuple[float, float], unit: float, line: str,
                  hint: str, buttons: list[tuple[str, str, bool]], widths: list[float], line_width: float) -> str:
        visuals = surface_visuals()
        imgui.set_next_window_pos(lo, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((hi[0] - lo[0], hi[1] - lo[1]), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        clicked = ""
        try:
            if imgui.begin("##SceneBuildHud", False, _FLAGS)[0]:
                dl = imgui.get_window_draw_list()
                draw_framed_surface(dl, lo, hi, unit=unit, rounding=12 * unit)
                text_lo = (lo[0] + _PAD * unit, lo[1])
                text_hi = (text_lo[0] + line_width, hi[1])
                color = visuals["warning"] if build.state == "stopped" else visuals["text"]
                scene_label(dl, text_lo, text_hi, line, unit=unit, size=NOTE.px, color=color)
                imgui.set_cursor_screen_pos(text_lo)
                imgui.invisible_button("##SceneBuildHudLine", (max(1.0, line_width), hi[1] - lo[1]))
                if hint and imgui.is_item_hovered():
                    request_item_tooltip(hint)
                x = text_hi[0] + _PAD * unit
                y = lo[1] + (_BAR - _BUTTON) * .5 * unit
                for (key, label, enabled), button_width in zip(buttons, widths):
                    imgui.set_cursor_screen_pos((x, y))
                    pressed = scene_button(f"##SceneBuildHud:{key}", label, size=(button_width, _BUTTON * unit),
                                           unit=unit, enabled=enabled, selected=key == "list" and self._open == build.id,
                                           label_size=ACTION.px, danger=key == "stop",
                                           glyph="close" if key == "close" else "")
                    self.button_rects[key] = ((x, y), (x + button_width, y + _BUTTON * unit))
                    # Only the hovered button asks for its card; otherwise the last one wins.
                    hovered = mouse_hovering_rect((x, y), (x + button_width, y + _BUTTON * unit))
                    if hovered and key == "revert":
                        # The first line is the card's title, which never wraps; the rest wraps.
                        request_item_tooltip(
                            _T("Undo build", SCENE_BUILD_TCTX) + "\n" + _T(
                                "Put every object of this build back to its blockout in one Undo "
                                "step; the models stay in each object's versions.", SCENE_BUILD_TCTX),
                            max_width=imgui.get_font_size() * 22.0,
                        )
                    elif hovered and key == "close":
                        request_item_tooltip(_T("Close", SCENE_BUILD_TCTX))
                    if pressed:
                        clicked = key
                    x += button_width + _GAP * unit
            imgui.end()
        finally:
            imgui.pop_style_var()
            imgui.pop_style_var()
        return clicked

    def _draw_list(self, build: SceneBuild, origin: tuple[float, float], unit: float, bottom: float) -> Rect:
        visuals = surface_visuals()
        groups = list_groups(build)
        rows = sum(1 + len(members) for _title, members in groups)
        height = min(_LIST_ROWS, max(1, rows)) * _ROW * unit + 2 * _PAD * unit
        height = max(_ROW * unit, min(height, bottom - origin[1] - _MARGIN * unit))
        width = _LIST_WIDTH * unit
        lo, hi = origin, (origin[0] + width, origin[1] + height)
        imgui.set_next_window_pos(lo, imgui.Cond.ALWAYS)
        imgui.set_next_window_size((width, height), imgui.Cond.ALWAYS)
        imgui.push_style_var(imgui.StyleVar.WINDOW_PADDING, (_PAD * unit, _PAD * unit))
        imgui.push_style_var(imgui.StyleVar.WINDOW_BORDER_SIZE, 0.0)
        try:
            if imgui.begin("##SceneBuildHudList", False, _LIST_FLAGS)[0]:
                dl = imgui.get_window_draw_list()
                draw_framed_surface(dl, lo, hi, unit=unit, rounding=12 * unit)
                for title, members in groups:
                    row_lo = imgui.get_cursor_screen_pos()
                    scene_label(dl, row_lo, (row_lo[0] + width - 2 * _PAD * unit, row_lo[1] + _ROW * unit),
                                f"{title} · {len(members)}", unit=unit, size=NOTE.px, color=visuals["muted"])
                    imgui.dummy((1.0, _ROW * unit))
                    for slot in members:
                        row_lo = imgui.get_cursor_screen_pos()
                        row_hi = (row_lo[0] + width - 2 * _PAD * unit, row_lo[1] + _ROW * unit)
                        scene_label(dl, (row_lo[0] + _PAD * unit, row_lo[1]), row_hi, _slot_row(slot),
                                    unit=unit, size=NOTE.px,
                                    color=visuals["warning"] if slot.state == "failed" else visuals["text"])
                        imgui.invisible_button(f"##SceneBuildSlot:{slot.slot_id}",
                                               (max(1.0, row_hi[0] - row_lo[0]), _ROW * unit))
                        if slot.note:
                            request_item_tooltip(note_text(slot.note))
            imgui.end()
        finally:
            imgui.pop_style_var()
            imgui.pop_style_var()
        return lo, hi

    def _act(self, build: SceneBuild, key: str) -> None:
        if key == "list":
            self._open = "" if self._open == build.id else build.id
        elif key == "stop":
            stop_build(build.id)
        elif key == "close":
            BUILDS.collapse(build.id)
            self._open = ""
        elif key == "revert":
            build_id = build.id
            self.app.schedule_action(lambda _context: self._revert(build_id))

    def _revert(self, build_id: str) -> None:
        """Main thread, outside the draw: every slot back to its blockout in one Undo step."""
        # The operator module imports the Studio's panels, so it is imported when used (a cycle otherwise).
        from ...ops.agent_data_action import run_agent_data_action
        try:
            run_agent_data_action("scene_build_revert", {"build_id": build_id})
        except (ValueError, RuntimeError) as exc:
            logger.warning("The scene build could not be undone: %s", exc)
            self.app.push_error_message(_T("The scene build could not be undone", SCENE_BUILD_TCTX))


def note_text(note: str) -> str:
    """A slot's note in words: its first line (a code or a message id) translated, any detail after it as it came."""
    head, _newline, detail = note.partition("\n")
    words = _T(_NOTES.get(head, head))
    return f"{words}\n{detail}" if detail else words


def _slot_row(slot: BuildSlot) -> str:
    """One object of the list: its name, its route and the hero building it."""
    parts = [slot.name, route_label(slot.route)]
    if slot.writer_name:
        parts.append(slot.writer_name)
    return " · ".join(parts)


__all__ = ["ROUTE_LABELS", "ROUTE_ORDER", "SceneBuildHud", "build_hint", "build_line", "clock", "drop_below",
           "list_groups", "note_text", "revertible", "route_label", "route_parts"]

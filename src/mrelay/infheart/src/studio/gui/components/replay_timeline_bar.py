"""The whole-task replay's bar: controls, chapters and a multi-lane timeline, like a video editor.

A dark plate under Studio's header, like the stage bar (``stage_bar.py``):

- the head holds the title and the replay's controls: previous step, play or pause, next step, the speed and Close
  ("Play again" and Close once it reached the end);
- the chapter row holds the task's chapters (接取 / 分析 / 分派 / 建造 / 生成 / 整理 / 完成): the current one is filled,
  the ones behind read normal, the ones ahead muted; clicking one goes there;
- one lane per hero, then the user's and the camera's: each lane's name in its color on the left, its clips on the
  track. A generation or a background build is hatched under its own clips; the current clip is outlined; a
  filtered-out lane is dim. A playhead crosses every lane. Clicking a lane's name shows only that one's steps;
  clicking the track goes to that moment; hovering a clip says what it is.

Folded (``collapsed``), the bar is one strip: a grip, the title, the whole task's progress (click to go there,
double-click to unfold), the chapter and hero now, and previous / play / next / unfold / Close. Unfolded, the same
chevron sits in the same place to fold it again. The grip and the title drag the bar (``drag``); a double-click on
them asks the owner to put it back in the middle (``recenter``).

The owner localizes every label, sizes the bar (``replay_bar_size``), places it and owns the replay; the bar reports
one action per frame.
"""
from __future__ import annotations

from dataclasses import dataclass

from slimgui import imgui

from ..app.themes.manager import get_theme
from ..paint import draw_smooth_rect, draw_smooth_rect_filled
from ..scene_surfaces import scene_button, scene_button_width
from ..tooltip import request_item_tooltip
from ..typography import ACTION
from ..widgets import mouse_hovering_rect
from .demo_bar import DemoBarFonts
from .stage_bar import StageBarAction, StageBarLabels

Color = tuple[float, float, float, float]
Rect = tuple[float, float, float, float]

_HEAD = 48.
_CHAPTERS = 38.
_LANE = 30.
_LABEL = 118.
_PAD = 10.
_BUTTON = 36.
_GAP = 6.
_RADIUS = 14.
_CHIP_GAP = 6.
_CLIP = 16.
_SPAN = 22.
_PLATE = (.071, .075, .086, .94)
_EDGE = (.27, .275, .306, 1.)
_PLAYHEAD = (1., 1., 1., .95)
# The folded strip: its height, the grip's width, the progress line's height and least width.
_STRIP = 44.
_GRIP = 18.
_STRIP_BUTTON = 32.
_LINE = 6.
_LINE_MIN = 90.
_PROGRESS = (.486, .498, .973, 1.)
_CURRENT = (.965, .796, .184, 1.)


@dataclass(frozen=True)
class ReplayChapter:
    key: str
    label: str
    # "current", "done" (behind) or "ahead".
    state: str = "ahead"


@dataclass(frozen=True)
class ReplayLane:
    key: str
    name: str
    color: Color
    avatar: int = 0
    dim: bool = False
    current: bool = False
    tip: str = ""


@dataclass(frozen=True)
class ReplayClip:
    lane: str
    start: float
    end: float
    color: Color
    hatched: bool = False
    current: bool = False
    dim: bool = False
    tip: str = ""


@dataclass(frozen=True)
class ReplayBarSpec:
    title: str
    labels: StageBarLabels
    chapters: tuple[ReplayChapter, ...]
    lanes: tuple[ReplayLane, ...]
    clips: tuple[ReplayClip, ...]
    total: float
    playhead: float
    paused: bool = False
    speed: str = "1x"
    ended: bool = False
    # Filming the replay: the head shows a red dot and only Close.
    recording: bool = False
    # Folded into one strip; ``detail`` is the chapter and hero now ("建造 · Hertz").
    collapsed: bool = False
    detail: str = ""
    # A lane's height in design px (0: the default); the owner shrinks lanes to fit a short stage.
    lane: float = 0.
    # The grip's hover note.
    grip_tip: str = ""


@dataclass(frozen=True)
class ReplayBarResult:
    action: StageBarAction
    # The lane clicked (ROW), the chapter clicked and the timeline time clicked (SEEK).
    row: str
    controls: dict[str, Rect]
    chapter: str = ""
    time: float = -1.
    # How far the grip was dragged this frame; a double-click on the grip puts the bar back in the middle.
    drag: tuple[float, float] = (0., 0.)
    recenter: bool = False


def _text_size(font: imgui.Font, size: float, text: str) -> tuple[float, float]:
    imgui.push_font(font, size)
    try:
        return tuple(imgui.calc_text_size(text))
    finally:
        imgui.pop_font()


def _buttons(spec: ReplayBarSpec, unit: float) -> list[tuple[str, str, float]]:
    """The head's buttons, left to right; the fold chevron always sits just left of Close."""
    square = (_STRIP_BUTTON if spec.collapsed else _BUTTON) * unit
    labels = spec.labels
    tail = [("toggle", "", square), ("close", "", square)]
    if spec.recording:
        return tail
    if spec.ended:
        return [("again", labels.again, scene_button_width(labels.again, unit=unit, label_size=ACTION.px)), *tail]
    steps = [("back", "", square), ("play" if spec.paused else "pause", "", square), ("forward", "", square)]
    if spec.collapsed:
        return [*steps, *tail]
    speed = max(square, scene_button_width(spec.speed, unit=unit, label_size=ACTION.px))
    return [*steps, ("speed", spec.speed, speed), *tail]


def _lane_height(spec: ReplayBarSpec) -> float:
    return spec.lane if spec.lane > 0 else _LANE


def _chip_width(chapter: ReplayChapter, fonts: DemoBarFonts, unit: float) -> float:
    return _text_size(fonts.title, ACTION.px * unit, chapter.label)[0] + 24. * unit


def replay_bar_size(spec: ReplayBarSpec, fonts: DemoBarFonts, *, unit: float = 1.) -> tuple[float, float]:
    """The bar's least width and its height for ``spec``."""
    buttons = _buttons(spec, unit)
    if spec.collapsed:
        # Pads, the grip, the gaps around the progress line and the line itself, as ``draw_replay_bar`` lays them.
        width = (_PAD * 2 + _GRIP + 6. + 16. + 12. + _LINE_MIN + 14.) * unit
        width += _text_size(fonts.title, ACTION.px * unit, spec.title)[0]
        width += sum(item[2] for item in buttons) + _GAP * unit * (len(buttons) - 1)
        return width, _STRIP * unit
    head = (_PAD * 2 + 4. + _GRIP) * unit + _text_size(fonts.title, ACTION.px * unit, spec.title)[0] + 16. * unit
    head += sum(item[2] for item in buttons) + _GAP * unit * (len(buttons) - 1)
    chips = sum(_chip_width(chapter, fonts, unit) for chapter in spec.chapters)
    chips += _CHIP_GAP * unit * max(0, len(spec.chapters) - 1) + _PAD * 2 * unit
    height = (_HEAD + (_CHAPTERS if spec.chapters else 0.) + _lane_height(spec) * len(spec.lanes) + _PAD) * unit
    return max(head, chips, 520. * unit), height


def replay_bar_rows(spec: ReplayBarSpec) -> tuple[float, float]:
    """The unfolded bar's height without its lanes and a lane's default height, in design px."""
    return _HEAD + (_CHAPTERS if spec.chapters else 0.) + _PAD, _LANE


def _fit(font: imgui.Font, size: float, text: str, width: float) -> str:
    if _text_size(font, size, text)[0] <= width:
        return text
    while text and _text_size(font, size, text + "…")[0] > width:
        text = text[:-1]
    return text + "…"


def _with_alpha(color: Color, alpha: float) -> int:
    return imgui.get_color_u32((color[0], color[1], color[2], color[3] * alpha))


def _draw_hatch(dl: imgui.DrawList, lo: tuple[float, float], hi: tuple[float, float], color: Color,
                unit: float) -> None:
    """A background span: a faint fill with diagonal stripes."""
    draw_smooth_rect_filled(dl, lo, hi, _with_alpha(color, .16), 4. * unit, target="controls")
    dl.push_clip_rect(lo, hi, True)
    try:
        step = 7. * unit
        height = hi[1] - lo[1]
        x = lo[0] - height
        stripe = _with_alpha(color, .55)
        while x < hi[0]:
            dl.add_line((x, hi[1]), (x + height, lo[1]), stripe, max(1., 1.4 * unit))
            x += step
    finally:
        dl.pop_clip_rect()
    draw_smooth_rect(dl, lo, hi, _with_alpha(color, .6), 4. * unit, max(1., unit), target="controls")


def _draw_grip(dl: imgui.DrawList, left: float, middle: float, unit: float, hovered: bool) -> None:
    """Six dots: the handle that drags the bar."""
    color = imgui.get_color_u32((1., 1., 1., .7 if hovered else .38))
    for column in range(2):
        for row in range(3):
            dl.add_circle_filled((left + (5. + column * 6.) * unit, middle + (row - 1) * 6. * unit), 1.6 * unit, color,
                                 8)


def _draw_handle(ident: str, dl: imgui.DrawList, spec: ReplayBarSpec, fonts: DemoBarFonts, lo: tuple[float, float],
                 middle: float, height: float, right: float, unit: float,
                 controls: dict[str, Rect]) -> tuple[float, tuple[float, float], bool]:
    """The grip and the title, one handle: dragging it moves the bar, a double-click puts it back in the middle.
    Returns where the title ends, how far it was dragged this frame and whether it was double-clicked."""
    palette = get_theme().palette
    left = lo[0] + _PAD * unit
    grip_left = left
    left += _GRIP * unit
    if spec.recording:
        dl.add_circle_filled((left + 6. * unit, middle), 6. * unit, imgui.get_color_u32((.95, .26, .26, 1.)), 20)
        left += 20. * unit
    imgui.push_font(fonts.title, ACTION.px * unit)
    try:
        title = _fit(fonts.title, imgui.get_font_size(), spec.title, max(0., right - left))
        text_width, text_height = imgui.calc_text_size(title)
        dl.add_text(fonts.title, imgui.get_font_size(), (left, middle - text_height * .5),
                    imgui.get_color_u32(palette.text), title)
    finally:
        imgui.pop_font()
    end = left + text_width
    top = middle - height * .5
    imgui.set_cursor_screen_pos((grip_left, top))
    imgui.invisible_button(f"{ident}:grip", (max(1., end - grip_left + 6. * unit), max(1., height)))
    hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
    drag = (0., 0.)
    if active and imgui.is_mouse_dragging(imgui.MouseButton.LEFT, 2.):
        delta = imgui.get_io().mouse_delta
        drag = (float(delta[0]), float(delta[1]))
    recenter = hovered and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT)
    if hovered and not active and spec.grip_tip:
        request_item_tooltip(spec.grip_tip)
    _draw_grip(dl, grip_left, middle, unit, hovered or active)
    controls["grip"] = (grip_left, top, end - grip_left + 6. * unit, height)
    return end, drag, recenter


def _draw_strip_line(ident: str, dl: imgui.DrawList, spec: ReplayBarSpec, fonts: DemoBarFonts, left: float,
                     right: float, middle: float, unit: float,
                     controls: dict[str, Rect]) -> tuple[float, bool]:
    """The folded strip's middle: the whole task's progress, then the chapter and hero now. A click on the line goes
    to that moment (returns its time, or -1); a double-click anywhere here unfolds the bar."""
    palette = get_theme().palette
    size_px = ACTION.px * unit
    detail = spec.detail
    detail_width = 0.
    if detail:
        detail = _fit(fonts.body, size_px, detail, max(0., (right - left) * .45))
        detail_width = _text_size(fonts.body, size_px, detail)[0] + 12. * unit
    line_left, line_right = left, max(left + 1., right - detail_width)
    height = _LINE * unit
    line_lo = (line_left, middle - height * .5)
    line_hi = (line_right, middle + height * .5)
    draw_smooth_rect_filled(dl, line_lo, line_hi, imgui.get_color_u32((1., 1., 1., .12)), height * .5,
                            target="controls")
    total = max(spec.total, 1e-6)
    fraction = max(0., min(1., spec.playhead / total))
    if fraction > 0:
        draw_smooth_rect_filled(dl, line_lo, (line_left + max(height, (line_right - line_left) * fraction), line_hi[1]),
                                imgui.get_color_u32(_PROGRESS), height * .5, target="controls")
    if detail:
        dl.add_text(fonts.body, size_px, (line_right + 12. * unit, middle - size_px * .55),
                    imgui.get_color_u32(palette.text_muted), detail)
    hit = 24. * unit
    imgui.set_cursor_screen_pos((line_left, middle - hit * .5))
    clicked = imgui.invisible_button(f"{ident}:line", (max(1., right - line_left), hit))
    unfold = imgui.is_item_hovered() and imgui.is_mouse_double_clicked(imgui.MouseButton.LEFT)
    controls["line"] = (line_left, middle - hit * .5, line_right - line_left, hit)
    seek = -1.
    mouse = imgui.get_mouse_pos()
    if clicked and not unfold and line_left <= mouse[0] <= line_right:
        seek = (mouse[0] - line_left) / max(1., line_right - line_left) * total
    return seek, unfold


def draw_replay_bar(ident: str, spec: ReplayBarSpec, fonts: DemoBarFonts, size: tuple[float, float], *,
                    unit: float = 1.) -> ReplayBarResult:
    """Draw the bar at the cursor over ``size`` and return the action clicked this frame."""
    palette = get_theme().palette
    lo = tuple(imgui.get_cursor_screen_pos())
    hi = (lo[0] + size[0], lo[1] + size[1])
    dl = imgui.get_window_draw_list()
    radius = (_STRIP * .5 if spec.collapsed else _RADIUS) * unit
    draw_smooth_rect_filled(dl, (lo[0], lo[1] + 6. * unit), (hi[0], hi[1] + 10. * unit),
                            imgui.get_color_u32((0., 0., 0., .35)), radius, target="surfaces")
    draw_smooth_rect_filled(dl, lo, hi, imgui.get_color_u32(_PLATE), radius, target="surfaces")
    draw_smooth_rect(dl, lo, hi, imgui.get_color_u32(_EDGE), radius, max(1., unit), target="surfaces")
    controls: dict[str, Rect] = {}
    action, row_key, chapter_key = StageBarAction.NONE, "", ""
    # The head: the grip and title (with a red dot while filming), then the controls.
    head = (_STRIP if spec.collapsed else _HEAD) * unit
    middle = lo[1] + head * .5
    labels = spec.labels
    tips = {"pause": labels.pause, "play": labels.play, "speed": labels.speed, "close": labels.close,
            "back": labels.back, "forward": labels.forward,
            "toggle": labels.expand if spec.collapsed else labels.collapse}
    glyphs = {"pause": "pause", "play": "play", "close": "close", "back": "step_back", "forward": "step_forward",
              "again": "refresh", "toggle": "chevron_down" if spec.collapsed else "chevron_up"}
    square = (_STRIP_BUTTON if spec.collapsed else _BUTTON) * unit
    buttons = _buttons(spec, unit)
    x = hi[0] - _PAD * unit - sum(item[2] for item in buttons) - _GAP * unit * (len(buttons) - 1)
    title_room = x - 16. * unit - (_LINE_MIN * unit + 12. * unit if spec.collapsed else 0.)
    title_end, drag, recenter = _draw_handle(ident, dl, spec, fonts, lo, middle, head - 8. * unit, title_room, unit,
                                             controls)
    seek_time = -1.
    unfold = False
    if spec.collapsed:
        seek_time, unfold = _draw_strip_line(ident, dl, spec, fonts, title_end + 14. * unit, x - 14. * unit, middle,
                                             unit, controls)
        if seek_time >= 0:
            action = StageBarAction.SEEK
    imgui.push_font(fonts.title, ACTION.px * unit)
    try:
        for key, label, width in buttons:
            imgui.set_cursor_screen_pos((x, middle - square * .5))
            clicked = scene_button(f"{ident}:{key}", label, glyph=glyphs.get(key, "") if not label else "",
                                   size=(width, square), unit=unit, kind="tile", primary=key == "again",
                                   label_size=ACTION.px)
            item_lo, item_hi = imgui.get_item_rect_min(), imgui.get_item_rect_max()
            controls[key] = (item_lo[0], item_lo[1], item_hi[0] - item_lo[0], item_hi[1] - item_lo[1])
            if key in tips and imgui.is_item_hovered():
                request_item_tooltip(tips[key])
            if clicked:
                action = StageBarAction(key)
            x += width + _GAP * unit
    finally:
        imgui.pop_font()
    if unfold and action is StageBarAction.NONE:
        action = StageBarAction.TOGGLE
    if spec.collapsed:
        imgui.set_cursor_screen_pos(lo)
        imgui.dummy(size)
        return ReplayBarResult(action, row_key, controls, chapter_key, seek_time, drag, recenter)
    top = lo[1] + _HEAD * unit
    # Chapters.
    if spec.chapters:
        x = lo[0] + _PAD * unit
        height = 28. * unit
        chip_top = top + (_CHAPTERS * unit - height) * .5
        imgui.push_font(fonts.title, ACTION.px * unit)
        try:
            for chapter in spec.chapters:
                width = _chip_width(chapter, fonts, unit)
                imgui.set_cursor_screen_pos((x, chip_top))
                clicked = imgui.invisible_button(f"{ident}:chapter:{chapter.key}", (width, height))
                hovered = imgui.is_item_hovered()
                chip_lo, chip_hi = (x, chip_top), (x + width, chip_top + height)
                if chapter.state == "current":
                    draw_smooth_rect_filled(dl, chip_lo, chip_hi, imgui.get_color_u32(_CURRENT), height * .5,
                                            target="controls")
                    ink = (.08, .08, .09, 1.)
                else:
                    fill = (1., 1., 1., .12 if hovered else .06)
                    draw_smooth_rect_filled(dl, chip_lo, chip_hi, imgui.get_color_u32(fill), height * .5,
                                            target="controls")
                    ink = palette.text if chapter.state == "done" else palette.text_muted
                size_px = imgui.get_font_size()
                text_width = imgui.calc_text_size(chapter.label)[0]
                dl.add_text(fonts.title, size_px, (x + (width - text_width) * .5, chip_top + (height - size_px) * .5),
                            imgui.get_color_u32(ink), chapter.label)
                controls["chapter:" + chapter.key] = (x, chip_top, width, height)
                if clicked and action is StageBarAction.NONE:
                    action, chapter_key = StageBarAction.SEEK, chapter.key
                x += width + _CHIP_GAP * unit
        finally:
            imgui.pop_font()
        top += _CHAPTERS * unit
    # Lanes.
    lanes_top = top
    track_left = lo[0] + (_PAD + _LABEL) * unit
    track_right = hi[0] - _PAD * 1.5 * unit
    track_width = max(1., track_right - track_left)
    total = max(spec.total, 1e-6)

    def x_at(time: float) -> float:
        return track_left + track_width * max(0., min(1., time / total))

    lane_h = _lane_height(spec)
    lane_top: dict[str, float] = {}
    imgui.push_font(fonts.title, ACTION.px * unit)
    try:
        for lane in spec.lanes:
            lane_top[lane.key] = top
            row_lo = (lo[0] + _PAD * .5 * unit, top)
            row_hi = (track_left - 6. * unit, top + lane_h * unit)
            imgui.set_cursor_screen_pos(row_lo)
            clicked = imgui.invisible_button(f"{ident}:lane:{lane.key}", (row_hi[0] - row_lo[0], row_hi[1] - row_lo[1]))
            hovered = imgui.is_item_hovered()
            if hovered:
                draw_smooth_rect_filled(dl, row_lo, row_hi, imgui.get_color_u32((1., 1., 1., .07)), 8. * unit,
                                        target="controls")
                if lane.tip:
                    request_item_tooltip(lane.tip)
            fade = .35 if lane.dim else 1.
            centre = (row_lo[0] + 14. * unit, top + lane_h * unit * .5)
            dl.add_circle_filled(centre, 10. * unit, _with_alpha(lane.color, fade), 24)
            if lane.avatar:
                portrait = 8.5 * unit
                dl.add_image_rounded(lane.avatar, (centre[0] - portrait, centre[1] - portrait),
                                     (centre[0] + portrait, centre[1] + portrait), (0., 0.), (1., 1.),
                                     imgui.get_color_u32((1., 1., 1., fade)), portrait)
            if lane.current:
                dl.add_circle(centre, 12.5 * unit, imgui.get_color_u32(_PLAYHEAD), 24, max(1., 1.4 * unit))
            size_px = imgui.get_font_size()
            name_left = centre[0] + 16. * unit
            name = _fit(fonts.title, size_px, lane.name, row_hi[0] - name_left - 4. * unit)
            dl.add_text(fonts.title, size_px, (name_left, centre[1] - size_px * .5), _with_alpha(lane.color, fade),
                        name)
            controls["lane:" + lane.key] = (row_lo[0], row_lo[1], row_hi[0] - row_lo[0], row_hi[1] - row_lo[1])
            if clicked and action is StageBarAction.NONE:
                action, row_key = StageBarAction.ROW, lane.key
            # The lane's track.
            dl.add_line((track_left, top + lane_h * unit - .5), (track_right, top + lane_h * unit - .5),
                        imgui.get_color_u32((1., 1., 1., .05)), 1.)
            top += lane_h * unit
    finally:
        imgui.pop_font()
    lanes_bottom = top
    # Clips: hatched spans first, then each entry's clip.
    hovered_tip = ""
    mouse = imgui.get_mouse_pos()
    in_track = mouse_hovering_rect((track_left, lanes_top), (track_right, lanes_bottom))
    for hatched in (True, False):
        for clip in spec.clips:
            if clip.hatched != hatched or clip.lane not in lane_top:
                continue
            middle_y = lane_top[clip.lane] + lane_h * unit * .5
            half = (_SPAN if clip.hatched else _CLIP) * unit * .5
            x1, x2 = x_at(clip.start), x_at(clip.end)
            x2 = max(x2 - 1.5 * unit, x1 + 2. * unit)
            clip_lo, clip_hi = (x1, middle_y - half), (x2, middle_y + half)
            fade = .35 if clip.dim else 1.
            if clip.hatched:
                _draw_hatch(dl, clip_lo, clip_hi, (clip.color[0], clip.color[1], clip.color[2], fade), unit)
            else:
                draw_smooth_rect_filled(dl, clip_lo, clip_hi, _with_alpha(clip.color, .85 * fade), 4. * unit,
                                        target="controls")
                if clip.current:
                    draw_smooth_rect(dl, (x1 - 1.5 * unit, clip_lo[1] - 1.5 * unit),
                                     (x2 + 1.5 * unit, clip_hi[1] + 1.5 * unit), imgui.get_color_u32(_PLAYHEAD),
                                     5. * unit, max(1., 1.6 * unit), target="controls")
            if in_track and clip.tip and x1 <= mouse[0] <= x2 and clip_lo[1] <= mouse[1] <= clip_hi[1]:
                if not hovered_tip or not clip.hatched:
                    hovered_tip = clip.tip
    # The track is one button: clicking it goes to that moment.
    imgui.set_cursor_screen_pos((track_left, lanes_top))
    if lanes_bottom > lanes_top and imgui.invisible_button(f"{ident}:track", (track_width, lanes_bottom - lanes_top)):
        if action is StageBarAction.NONE:
            action = StageBarAction.SEEK
            seek_time = (mouse[0] - track_left) / track_width * total
    controls["track"] = (track_left, lanes_top, track_width, lanes_bottom - lanes_top)
    if hovered_tip and imgui.is_item_hovered():
        request_item_tooltip(hovered_tip)
    # The playhead.
    if spec.lanes:
        head_x = x_at(spec.playhead)
        dl.add_line((head_x, lanes_top - 4. * unit), (head_x, lanes_bottom), imgui.get_color_u32(_PLAYHEAD),
                    max(1., 2. * unit))
        tab = 6. * unit
        dl.add_triangle_filled((head_x - tab, lanes_top - 6. * unit), (head_x + tab, lanes_top - 6. * unit),
                               (head_x, lanes_top + 2. * unit), imgui.get_color_u32(_PLAYHEAD))
        controls["playhead"] = (head_x - tab, lanes_top - 6. * unit, tab * 2, lanes_bottom - lanes_top + 6. * unit)
    imgui.set_cursor_screen_pos(lo)
    imgui.dummy(size)
    return ReplayBarResult(action, row_key, controls, chapter_key, seek_time, drag, recenter)


__all__ = ["ReplayBarResult", "ReplayBarSpec", "ReplayChapter", "ReplayClip", "ReplayLane", "draw_replay_bar",
           "replay_bar_rows", "replay_bar_size"]

"""大师运镜 camera styles: what shows for how many heroes and where each panel stands (pure math, no Blender, no ImGui).

``heroes_mode`` turns the camera style preference and the number of lanes into what is shown: comic panels, a main
view with insets or one inset, live switching or following one hero (no panels), the main view's own styles (top-down
map, orbit, a hero's view; these need no hero) or nothing. ``comic_layout`` cuts the stage into rows of slanted panels
with gutters between them; the acting hero's panel grows. ``pip_layout`` stacks small insets along the right edge.
``FrameGuard`` steps the rendering styles down while the viewport runs slow; ``map_fit`` places the corner minimap.

Coordinates are screen units with y down; a rect is ``(x1, y1, x2, y2)``. A panel's quad runs top-left, top-right,
bottom-right, bottom-left.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

Point = tuple[float, float]
Rect = tuple[float, float, float, float]
Quad = tuple[Point, Point, Point, Point]

# Camera styles, as the preference names them: the director's cut, one hero, panels rendered per hero, and the main
# view's own moves (no extra renders, also for one hero).
MODES = ("LIVE", "FOLLOW", "COMIC", "PIP", "INSET", "MAP", "ORBIT", "POV")
VIEW_STYLES = frozenset({"MAP", "ORBIT", "POV"})
# Styles that render a panel per shown hero (an offscreen draw each).
RENDERED = frozenset({"COMIC", "PIP", "INSET"})
# Each style's name, one-line tip and cost, as the preference, the settings row and the composer's menu show them
# (msgids; the translations are in i18n/translations/camera_director.py).
FREE = "No extra rendering"
STYLE_CHOICES = (
    ("LIVE", "Live switching", "Cut between heroes like a live broadcast", FREE),
    ("FOLLOW", "Follow one hero", "Stay with one hero; click a hero to switch", FREE),
    ("COMIC", "Comic panels", "Each hero in a panel; the one acting grows", "One render per hero, 11 fps"),
    ("PIP", "Main view and insets", "The acting hero fills the view, the others sit in small windows",
     "One render per inset, 8 fps"),
    ("INSET", "One inset", "The main view switches; one inset shows the hero acting now", "One render, 8 fps"),
    ("MAP", "Top-down map", "Looks straight down on everything; heroes are dots where they work", FREE),
    ("ORBIT", "Orbit", "A slow turntable around everything made", FREE),
    ("POV", "Hero's view", "Over the shoulder of the hero at work", FREE),
)
# Comic panels at most; more heroes than this switch live.
MAX_PANELS = 6
# Panels per row, top first, by the number of heroes.
COMIC_ROWS = {1: (1,), 2: (2,), 3: (1, 2), 4: (2, 2), 5: (2, 3), 6: (3, 3)}
# The acting panel is this much wider than its row's others, and its row this much taller (times how many
# more panels it holds than the shortest row).
GROW_WIDTH = 1.6
GROW_HEIGHT = 1.35
# Slant of the cuts between panels of a row (sideways run per unit of height) and of the cuts between rows
# (rise per unit of width).
SLANT = .12
TILT = .025
# Insets: share of the stage width, the narrowest and widest an inset gets (screen units at unit 1; never more
# than PIP_ROOM of the stage width) and their aspect.
PIP_SHARE = .3
PIP_MIN_WIDTH = 240.
PIP_MAX_WIDTH = 400.
PIP_ROOM = .45
PIP_ASPECT = 16 / 9
PIP_MIN_HEIGHT = 60.


@dataclass(frozen=True)
class Panel:
    index: int
    quad: Quad

    @property
    def rect(self) -> Rect:
        xs = [p[0] for p in self.quad]
        ys = [p[1] for p in self.quad]
        return min(xs), min(ys), max(xs), max(ys)

    @property
    def area(self) -> float:
        """Shoelace area of the quad."""
        total = 0.
        for (x1, y1), (x2, y2) in zip(self.quad, self.quad[1:] + self.quad[:1]):
            total += x1 * y2 - x2 * y1
        return abs(total) * .5


def heroes_mode(preference: str, lanes: int) -> str:
    """What the camera style shows for ``lanes`` heroes: a style of ``MODES``, or "" (the single camera).

    The main view's styles (map, orbit, a hero's view) apply with any number of heroes; the others need two heroes
    or more, and more heroes than comic panels or insets fit switch live."""
    mode = preference if preference in MODES else "LIVE"
    if mode in VIEW_STYLES:
        return mode
    if lanes < 2:
        return ""
    if mode in {"COMIC", "PIP"} and lanes > MAX_PANELS:
        return "LIVE"
    return mode


def inset_lane(keys: Sequence[str], kinds: Sequence[str], sinces: Sequence[float], main: str,
               previous: str = "") -> str:
    """The one inset's hero (单小窗): the newest acting hero other than the main view's; with none acting, the one the
    inset showed, else the first other hero. Empty without another hero."""
    others = [index for index, key in enumerate(keys) if key != main]
    if not others:
        return ""
    acting = acting_index([kinds[index] for index in others], [sinces[index] for index in others])
    if acting >= 0:
        return keys[others[acting]]
    if previous in keys and previous != main:
        return previous
    return keys[others[0]]


# The frame rate guard: below LOW_FPS for LOW_FOR seconds, a rendering style steps down once (and again after as
# long in the lower style); frames further apart than GAP are pauses between redraws, not slow frames.
LOW_FPS = 30.
LOW_FOR = 3.
GAP = 1.
FALLBACK = {"COMIC": "INSET", "PIP": "INSET", "INSET": "LIVE"}
_LEVEL = {"LIVE": 0, "INSET": 1, "PIP": 2, "COMIC": 2}


class FrameGuard:
    """Watches the frame rate while panels render and caps the style for the rest of the run (``reset`` lifts it)."""

    def __init__(self, smoothing: float = .2) -> None:
        self.smoothing = smoothing
        self.cap = ""
        self.rate = 0.
        self._last = -1.
        self._low_since = -1.

    def reset(self) -> None:
        self.cap = ""
        self.rate = 0.
        self._last = -1.
        self._low_since = -1.

    def apply(self, mode: str) -> str:
        """The style shown for ``mode`` under the current cap."""
        if self.cap and mode in _LEVEL and _LEVEL[mode] > _LEVEL[self.cap]:
            return self.cap
        return mode

    def frame(self, now: float, mode: str) -> str:
        """Note a drawn frame of ``mode`` (the style shown); returns the style it steps down to, else ""."""
        last, self._last = self._last, now
        if mode not in RENDERED:
            self._low_since = -1.
            return ""
        dt = now - last
        if last < 0. or dt <= 0. or dt > GAP:
            return ""
        rate = 1. / dt
        self.rate = rate if self.rate <= 0. else self.rate + (rate - self.rate) * self.smoothing
        if self.rate >= LOW_FPS:
            self._low_since = -1.
            return ""
        if self._low_since < 0.:
            self._low_since = now
            return ""
        if now - self._low_since < LOW_FOR:
            return ""
        self.cap = FALLBACK[mode]
        self._low_since = -1.
        self.rate = 0.
        return self.cap


def map_fit(bounds: Rect, rect: Rect, pad: float = 0.) -> tuple[float, float, float]:
    """Scale and offset that fit world ``bounds`` (x1, y1, x2, y2 on the ground, y up) centred into the screen
    ``rect`` (y down) less ``pad``: a world point (x, y) lands at (ox + x * s, oy - y * s)."""
    bx1, by1, bx2, by2 = bounds
    x1, y1, x2, y2 = rect[0] + pad, rect[1] + pad, rect[2] - pad, rect[3] - pad
    width, height = max(1e-6, bx2 - bx1), max(1e-6, by2 - by1)
    s = max(0., min((x2 - x1) / width, (y2 - y1) / height))
    ox = (x1 + x2) * .5 - (bx1 + bx2) * .5 * s
    oy = (y1 + y2) * .5 + (by1 + by2) * .5 * s
    return s, ox, oy


def acting_index(kinds: Sequence[str], sinces: Sequence[float]) -> int:
    """The lane that acts now (an edit or a screenshot), the latest to start; -1 when none acts."""
    best, best_since = -1, float("-inf")
    for index, (kind, since) in enumerate(zip(kinds, sinces)):
        if kind in {"act", "shot"} and since >= best_since:
            best, best_since = index, since
    return best


def _cross(y: float, m: float, cx: float, x: float, n: float, cy: float) -> Point:
    """Where the row cut ``y + m (X - cx)`` meets the panel cut ``x + n (Y - cy)``."""
    px = (x + n * (y - m * cx - cy)) / (1. - n * m)
    return px, y + m * (px - cx)


def comic_layout(stage: Rect, count: int, acting: int = -1, *, gutter: float = 12., slant: float = SLANT,
                 tilt: float = TILT) -> tuple[Panel, ...]:
    """Panels for ``count`` heroes (1..MAX_PANELS) in reading order; ``acting`` (an index or -1) grows."""
    rows = COMIC_ROWS.get(count)
    if rows is None:
        return ()
    x1, y1, x2, y2 = stage
    x1, y1, x2, y2 = x1 + gutter, y1 + gutter, x2 - gutter, y2 - gutter
    if x2 - x1 <= gutter * 2 or y2 - y1 <= gutter * 2:
        return ()
    cx = (x1 + x2) * .5
    half = gutter * .5
    # Which row and column each panel takes.
    places: list[tuple[int, int]] = []
    for row, size in enumerate(rows):
        places.extend((row, column) for column in range(size))
    acting_row = places[acting][0] if 0 <= acting < count else -1
    # The acting row grows; a row fuller than the shortest one grows more, so its panel outgrows a wide single.
    heights = [GROW_HEIGHT * rows[row] / min(rows) if row == acting_row and len(rows) > 1 else 1.
               for row in range(len(rows))]
    total = sum(heights)
    # Row cuts at the middle of the stage: y, and their tilt (outer edges stay level).
    cuts = [y1]
    for height in heights:
        cuts.append(cuts[-1] + (y2 - y1) * height / total)
    cuts[-1] = y2
    tilts = [0.] + [tilt * (1 if row % 2 == 0 else -1) for row in range(len(rows) - 1)] + [0.]
    panels: list[Panel] = []
    index = 0
    for row, size in enumerate(rows):
        top, bottom = cuts[row], cuts[row + 1]
        top_m, bottom_m = tilts[row], tilts[row + 1]
        top_y = top + (half if row > 0 else 0.)
        bottom_y = bottom - (half if row < len(rows) - 1 else 0.)
        cy = (top + bottom) * .5
        widths = [GROW_WIDTH if index + column == acting and size > 1 else 1. for column in range(size)]
        share = sum(widths)
        lines: list[tuple[float, float]] = [(x1, 0.)]
        x = x1
        for column in range(size - 1):
            x += (x2 - x1) * widths[column] / share
            lines.append((x, slant * (1 if (row + column) % 2 == 0 else -1)))
        lines.append((x2, 0.))
        for column in range(size):
            left_x, left_n = lines[column]
            right_x, right_n = lines[column + 1]
            left_x += half if column > 0 else 0.
            right_x -= half if column < size - 1 else 0.
            quad = (_cross(top_y, top_m, cx, left_x, left_n, cy), _cross(top_y, top_m, cx, right_x, right_n, cy),
                    _cross(bottom_y, bottom_m, cx, right_x, right_n, cy),
                    _cross(bottom_y, bottom_m, cx, left_x, left_n, cy))
            panels.append(Panel(index, quad))
            index += 1
    return tuple(panels)


def pip_layout(stage: Rect, count: int, *, unit: float = 1., gutter: float = 12.) -> tuple[Panel, ...]:
    """``count`` insets stacked from the top of the stage's right edge, shrunk to fit its height."""
    if count <= 0:
        return ()
    x1, y1, x2, y2 = stage
    room_w, room_h = x2 - x1 - gutter * 2, y2 - y1 - gutter * 2
    if room_w <= 0 or room_h <= 0:
        return ()
    width = min(max(room_w * PIP_SHARE, PIP_MIN_WIDTH * unit), PIP_MAX_WIDTH * unit, room_w * PIP_ROOM)
    height = width / PIP_ASPECT
    if count * height + (count - 1) * gutter > room_h:
        height = max(PIP_MIN_HEIGHT * unit, (room_h - (count - 1) * gutter) / count)
        width = height * PIP_ASPECT
    right, top = x2 - gutter, y1 + gutter
    panels = []
    for index in range(count):
        y = top + index * (height + gutter)
        if y + height > y2 - gutter + .5:
            break
        panels.append(Panel(index, ((right - width, y), (right, y), (right, y + height), (right - width, y + height))))
    return tuple(panels)


def quad_uv(quad: Quad, rect: Rect) -> tuple[Point, Point, Point, Point]:
    """Texture coordinates of the quad's corners in an image covering ``rect`` (offscreen images are bottom up)."""
    x1, y1, x2, y2 = rect
    w, h = max(1e-6, x2 - x1), max(1e-6, y2 - y1)
    return tuple(((x - x1) / w, 1. - (y - y1) / h) for x, y in quad)


def blend_quad(a: Quad, b: Quad, t: float) -> Quad:
    t = max(0., min(1., t))
    return tuple((pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t) for pa, pb in zip(a, b))


def shrink_quad(quad: Quad, factor: float) -> Quad:
    """The quad scaled about its centre (a panel coming on stage grows from a smaller one)."""
    cx = sum(p[0] for p in quad) * .25
    cy = sum(p[1] for p in quad) * .25
    return tuple((cx + (x - cx) * factor, cy + (y - cy) * factor) for x, y in quad)


__all__ = ["COMIC_ROWS", "FALLBACK", "STYLE_CHOICES", "FrameGuard", "LOW_FOR", "LOW_FPS", "MAX_PANELS", "MODES", "Panel", "RENDERED",
           "VIEW_STYLES", "acting_index", "blend_quad", "comic_layout", "heroes_mode", "inset_lane", "map_fit",
           "pip_layout", "quad_uv", "shrink_quad"]

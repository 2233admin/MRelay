# SPDX-License-Identifier: GPL-3.0-only
# InfHeartOS/src/studio/gui/agent_marks.py and studio/gui/components/demo_marks.py
from .guide_motion import Point, Rect, seeded

def cursor_shape(tip: Point, size: float) -> tuple[Point, ...]:
    """An arrow pointer with its tip at ``tip``; ``size`` is its height."""
    x, y = tip
    scale = size / 24.
    shape = ((0., 0.), (0., 18.), (5., 13.5), (8.5, 20.5), (11.5, 19.), (8., 12.), (14.5, 12.))
    return tuple((x + px * scale, y + py * scale) for px, py in shape)


CUE_SIDES = ("above-right", "above-left", "below-left")

def cue_corner(tip: Point, size: tuple[float, float], side: str, unit: float) -> Point:
    """The top-left corner of cues of ``size`` on ``side`` of the pointer's tip; on a left side
    their rows line up on the right edge, next to the pointer."""
    x, y = tip
    left = x + 26. * unit if side.endswith("right") else x - 26. * unit - size[0]
    return left, (y + 24. * unit) if side.startswith("below") else (y - 58. * unit)


def cue_side(tip: Point, size: tuple[float, float], safe: Rect, unit: float, *, seed: object,
             avoid: Point | None = None, sides: tuple[str, ...] = CUE_SIDES) -> str:
    """The side of the pointer the cues go on for a step: one that fits in ``safe`` and does not
    lie toward ``avoid`` (where the drag line will be), picked by the seed so it changes between
    steps; the first side when none fits."""
    order = list(sides)
    seeded(seed, "cue").shuffle(order)
    sx, sy, sw, sh = safe

    def fits(side: str) -> bool:
        left, top = cue_corner(tip, size, side, unit)
        return left >= sx and top >= sy and left + size[0] <= sx + sw and top + size[1] <= sy + sh

    def clear(side: str) -> bool:
        if avoid is None:
            return True
        left, top = cue_corner(tip, size, side, unit)
        return (left + size[0] * .5 - tip[0]) * avoid[0] + (top + size[1] * .5 - tip[1]) * avoid[1] <= 0.

    for side in order:
        if fits(side) and clear(side):
            return side
    return next((side for side in order if fits(side)), sides[0])



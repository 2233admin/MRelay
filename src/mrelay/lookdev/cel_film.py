# SPDX-License-Identifier: GPL-3.0-only
"""Colour as a film shows it: a negative, a print from it, and the light through its three dyes.

Colours are not bent one channel at a time. The layers of a film see a little of each other's light, and
every dye also stops some light that is not its own. So a rich colour comes out deeper and heavier than on
a screen, and a lamp loses its colour on the way to white. The public facts used: a negative rises by about
0.6 and a print by about 3 in its middle, and a middle grey is printed to densities of 1.09, 1.06 and 1.03
(Kodak, LAD for Vision Color Print Film). The curves and the shares of the dyes are our own approximation,
not a measured stock.

The same nodes stand in the material and in the compositor, so a surface looks alike with and without the
stand.
"""

from __future__ import annotations

import math

SEES = ((0.88, 0.10, 0.02), (0.05, 0.88, 0.07), (0.02, 0.10, 0.88))  # layer by layer, of red, green, blue
STOPS = (
    (0.93, 0.05, 0.02),
    (0.10, 0.84, 0.06),
    (0.03, 0.15, 0.82),
)  # by cyan, magenta and yellow
AIM = (1.09, 1.06, 1.03)
MOST = 3.6  # the blackest a print gets
NEGATIVE = (2.2, 0.52)  # range and rise, a little flatter for having been copied
RISE = 3.0
COUPLED = 0.28  # a layer that is developed holds the others back, which keeps colours apart
GREY = 0.18


def _steep(most, rise, at):
    """The steepness of an S curve in decades, for the rise it has where it is `at`."""
    return rise / (math.log(10) * at * (1 - at / most))


NEGATIVE_STEEP = _steep(NEGATIVE[0], NEGATIVE[1], NEGATIVE[0] / 2)
PRINT_STEEP = _steep(MOST, RISE, sum(AIM) / 3)
MIDDLE = [math.log10(MOST / a - 1) / PRINT_STEEP for a in AIM]


def _apply(rows, color):
    return [sum(a * b for a, b in zip(row, color, strict=True)) for row in rows]


def _through(color):
    seen = _apply(SEES, color)
    log = [math.log10(max(c, 1e-4) / GREY) for c in seen]
    dense = [NEGATIVE[0] * (1 / (1 + 10 ** (-NEGATIVE_STEEP * x)) - 0.5) for x in log]
    mean = sum(dense) / 3
    dense = [d + COUPLED * (d - mean) for d in dense]
    dyes = [MOST / (1 + 10 ** (PRINT_STEEP * (d + m))) for d, m in zip(dense, MIDDLE, strict=True)]
    return [10**-d for d in _apply(STOPS, dyes)]


# A stop is left above white paint, or a lamp would be no brighter than a shirt.
WHITE = _through((1.35, 1.35, 1.35))
# A print is made for a dark hall. For a screen in a lit room its contrast comes down, till the grey is a
# grey.
SHOWN = [math.log(GREY * 0.92) / math.log(g / w) for g, w in zip(_through((GREY,) * 3), WHITE, strict=True)]
VEIL = (0.0028, 0.0040, 0.0052)  # stray light in the projector: no black is empty
TINT = (1.0, 0.985, 0.945)  # and its lamp is a little warm


def shown(color, much=1.0):
    """A colour, linear Rec.709, after the film."""
    out = [(c / w) ** p for c, w, p in zip(_through(color), WHITE, SHOWN, strict=True)]
    out = [c * t + v for c, t, v in zip(out, TINT, VEIL, strict=True)]
    return tuple(a + (b - a) * much for a, b in zip(color, out, strict=True))


def _rows(t, rows, color):
    parts = {k: t.vec("DOT_PRODUCT", color, row) for k, row in enumerate(rows)}
    return t.node("ShaderNodeCombineXYZ", parts).outputs[0]


def nodes(t, color, much=1.0):
    """The same as `shown`, in nodes that both the material and the compositor have. Gives a vector."""

    def ten(value):
        return t.vec("POWER", (10.0, 10.0, 10.0), value)

    def all_(value):
        return (value, value, value)

    seen = t.vec("SCALE", t.vec("MAXIMUM", _rows(t, SEES, color), all_(1e-4)), 1 / GREY)
    # 10 to the minus k log10(x) is x to the minus k.
    low = t.vec("ADD", t.vec("POWER", seen, all_(-NEGATIVE_STEEP)), all_(1.0))
    dense = t.vec("SCALE", t.vec("SUBTRACT", t.vec("DIVIDE", all_(1.0), low), all_(0.5)), NEGATIVE[0])
    mean = t.vec("DOT_PRODUCT", dense, all_(1 / 3))
    mean = t.node("ShaderNodeCombineXYZ", {0: mean, 1: mean, 2: mean}).outputs[0]
    dense = t.vec("ADD", dense, t.vec("SCALE", t.vec("SUBTRACT", dense, mean), COUPLED))
    up = ten(t.vec("SCALE", t.vec("ADD", dense, tuple(MIDDLE)), PRINT_STEEP))
    dyes = t.vec("DIVIDE", all_(MOST), t.vec("ADD", up, all_(1.0)))
    light = ten(t.vec("SCALE", _rows(t, STOPS, dyes), -1.0))
    light = t.vec("POWER", t.vec("DIVIDE", light, tuple(WHITE)), tuple(SHOWN))
    light = t.vec("ADD", t.vec("MULTIPLY", light, TINT), VEIL)
    return t.either(much, color, light)

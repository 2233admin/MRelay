# SPDX-License-Identifier: GPL-3.0-only
"""The colours of a cel: one for each tone, chosen, never the base colour times black.

A colour designer turns the hue as the tone falls and keeps it rich. The rules below do that for a colour
nobody has chosen tones for; any of them can be written over. The colour space is Oklab (Björn Ottosson,
public domain).
"""

from __future__ import annotations

import math

TONES = ("shade", "deep", "light", "trace")


SHADE, DEEP = 0.80, 0.72  # how light the first shade is, of the base, and the second, of the first
RICH, TURN = 1.12, 0.42  # how much richer a shade is than its base, and how far its hue goes, radians
WARM, COOL = 15.0, 290.0  # where the hue of warm colours goes, and that of the others, degrees
# How the whole painting shifts with the hour: lightness, richness, a hue all lean to and how much, how much
# further the shades fall.
HOURS = {
    "昼": (1.0, 1.0, 300.0, 0.0, 1.0),
    "夕": (0.93, 1.05, 50.0, 0.045, 0.94),
    "夜": (0.76, 0.92, 235.0, 0.03, 0.86),
}


def _cbrt(x):
    return math.copysign(abs(x) ** (1 / 3), x)


def to_lab(rgb):
    r, g, b = rgb[:3]
    long = _cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    mid = _cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    short = _cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return (
        0.2104542553 * long + 0.7936177850 * mid - 0.0040720468 * short,
        1.9779984951 * long - 2.4285922050 * mid + 0.4505937099 * short,
        0.0259040371 * long + 0.7827717662 * mid - 0.8086757660 * short,
    )


def _to_rgb(lab):
    light, a, b = lab
    long = (light + 0.3963377774 * a + 0.2158037573 * b) ** 3
    mid = (light - 0.1055613458 * a - 0.0638541728 * b) ** 3
    short = (light - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return (
        4.0767416621 * long - 3.3077115913 * mid + 0.2309699292 * short,
        -1.2684380046 * long + 2.6097574011 * mid - 0.3413193965 * short,
        -0.0041960863 * long - 0.7034186147 * mid + 1.7076147010 * short,
    )


def from_lab(lab):
    """The nearest colour a screen can show: as light and of that hue, less rich where it has to be."""
    light = min(max(lab[0], 0.0), 1.0)
    low, high = 0.0, 1.0
    for _ in range(18):
        rich = (low + high) / 2
        fits = all(-1e-4 <= c <= 1.0001 for c in _to_rgb((light, lab[1] * rich, lab[2] * rich)))
        low, high = (rich, high) if fits else (low, rich)
    if all(-1e-4 <= c <= 1.0001 for c in _to_rgb((light, *lab[1:]))):
        low = 1.0
    return tuple(min(max(c, 0.0), 1.0) for c in _to_rgb((light, lab[1] * low, lab[2] * low)))


def _fall(lab, down, rich, toward, turn):
    """A darker tone. Its hue goes part of the way to another by the shorter side; a grey takes some."""
    light, a, b = lab
    chroma, hue, goal = math.hypot(a, b), math.atan2(b, a), math.radians(toward)
    away = (goal - hue + math.pi) % math.tau - math.pi
    hue += max(-turn, min(turn, away))
    a, b, grey = (
        chroma * rich * math.cos(hue),
        chroma * rich * math.sin(hue),
        max(0.0, 0.03 - chroma) * min(1.0, light * 2),
    )
    return (light * down, a + grey * math.cos(goal), b + grey * math.sin(goal))


def tones(base, hour="昼"):
    """base: linear Rec.709. Gives base and the four tones, linear Rec.709."""
    bright, rich, lean, much, further = HOURS[hour]
    light, a, b = to_lab(base)
    lean = math.radians(lean)
    lab = (light * bright, a * rich + much * math.cos(lean), b * rich + much * math.sin(lean))
    warm = 20.0 < math.degrees(math.atan2(lab[2], lab[1])) % 360 < 100.0 and math.hypot(*lab[1:]) > 0.03
    # Warm colours fall to red, as skin does; the others to blue, the colour of the sky's light.
    toward = WARM if warm else COOL
    shade = _fall(lab, SHADE * further, RICH, toward, TURN)
    deep = _fall(shade, DEEP * further, 1.0, toward, TURN * 0.6)
    high = (lab[0] + (1.0 - lab[0]) * 0.72, lab[1] * 0.45, lab[2] * 0.45)
    trace = _fall(shade, 0.80, 1.25, toward, 0.2)
    found = {"base": lab, "shade": shade, "deep": deep, "light": high, "trace": trace}
    return {k: from_lab(v) for k, v in found.items()}


def gains(hour="昼"):
    """The same fall for a painted texture: what multiplies its colour in each tone."""
    now = tones((0.5, 0.5, 0.5), hour)
    out = {k: tuple(c / 0.5 for c in now[k]) for k in ("base", "shade", "deep", "trace")}
    return out | {"light": (1.0, 1.0, 1.0)}

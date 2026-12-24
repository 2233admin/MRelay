# SPDX-License-Identifier: GPL-3.0-only
"""Adapted from InfHeartOS (Tripo), src/studio/gui/components/demo_marks.py
(drag_point) and src/studio/agent/tools/demo_tools.py (demo_pace).
MRelay adapts playback settings to Blender enum properties and adds pointer geometry.
"""
from math import hypot


def drag_point(start, end, progress):
    t = max(0., min(1., progress))
    eased = t * t * (3. - 2. * t)
    return start[0] + (end[0] - start[0]) * eased, start[1] + (end[1] - start[1]) * eased


def demo_pace(session):
    setting = getattr(session, "speed", "1")
    speed = float(setting) if setting in {"0.5", "1", "2", "4"} else 1.0
    return speed, setting == "step"


def pointer(tip, label):
    x, y = tip
    dx, dy = label[0] - x, label[1] - y
    length = max(1, hypot(dx, dy))
    dx, dy = dx / length, dy / length
    return [tip, (x+19*dx-7*dy, y+19*dy+7*dx), (x+19*dx+7*dy, y+19*dy-7*dx)]

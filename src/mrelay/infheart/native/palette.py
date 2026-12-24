# SPDX-License-Identifier: GPL-3.0-only
"""Shared sRGB UI colors. Codex Desktop 26.1209 dark theme and fixed neutral scale."""

def rgba(rgb: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    r, g, b = bytes.fromhex(rgb.removeprefix("#"))
    return r / 255, g / 255, b / 255, alpha


BG = rgba("#181818")
SURFACE = rgba("#212121")
RAISED = rgba("#282828")
HOVER = rgba("#303030")
LINE = rgba("#414141")
TEXT = rgba("#ffffff")
MUTED = rgba("#afafaf")
ACCENT = rgba("#339cff")
INK = BG

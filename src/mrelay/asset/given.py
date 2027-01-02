# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""What of the tool is at hand. Everything is, unless MRELAY_WITHOUT names parts to leave out: research/ablation
runs the same task with and without a part, to see whether the part earns its place."""

from __future__ import annotations

import os

PARTS = (
    "pictures",  # the drawn lines laid over the clay, and the close-up
    "wires",  # finished heads to learn from, in asset.wires and asset.section
    "checks",  # the table of checks and the gate of asset.walk
    "history",  # a moment kept with every look
)


def has(part):
    if part not in PARTS:
        raise ValueError(f"no such part: {part}")
    return part not in os.environ.get("MRELAY_WITHOUT", "").split(",")

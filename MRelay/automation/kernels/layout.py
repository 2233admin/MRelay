# SPDX-License-Identifier: GPL-3.0-only
import math
from typing import List, Tuple

def layout(sizes: List[Tuple[float, float, float]], gap: float) -> List[Tuple[float, float, float]]:
    if not isinstance(sizes, (list, tuple)):
        raise ValueError("sizes must be a list or tuple")
    if not isinstance(gap, (int, float)) or gap < 0:
        raise ValueError("gap must be a non‑negative number")
    for i, s in enumerate(sizes):
        if (not isinstance(s, (list, tuple)) or len(s) != 3 or
            any(not isinstance(v, (int, float)) or v <= 0 for v in s)):
            raise ValueError(f"sizes[{i}] must be (width, depth, height) with positive numbers")
    # Estimate target row width as sqrt of total footprint area
    total_area = sum(w * d for w, d, _ in sizes)
    target_width = math.sqrt(total_area) if total_area > 0 else 0

    positions = [None] * len(sizes)
    cur_x = cur_y = 0.0          # start of current row (bottom‑left corner)
    row_max_depth = 0.0
    row_width = 0.0

    for idx, (w, d, h) in enumerate(sizes):
        # decide whether to start a new row
        if row_width > 0 and row_width + gap + w > target_width:
            # move to next row
            cur_y += row_max_depth + gap
            cur_x = 0.0
            row_width = 0.0
            row_max_depth = 0.0

        # compute center position for this box
        cx = cur_x + w / 2.0
        cy = cur_y + d / 2.0
        cz = h / 2.0
        positions[idx] = (cx, cy, cz)

        # advance cursor for next box in the same row
        cur_x += w + gap
        row_width = cur_x - gap  # actual occupied width without trailing gap
        row_max_depth = max(row_max_depth, d)

    return positions

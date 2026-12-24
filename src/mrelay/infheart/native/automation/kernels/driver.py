# SPDX-License-Identifier: GPL-3.0-only
import math

def driver(x0, x1, y0, y1):
    for v in (x0, x1, y0, y1):
        if not isinstance(v, (int, float)):
            raise ValueError("All parameters must be numeric.")
        if not math.isfinite(v):
            raise ValueError("Parameters must be finite numbers.")
    if x0 == x1:
        raise ValueError("x0 and x1 must differ to define a line.")
    m = (y1 - y0) / (x1 - x0)
    b = y0 - m * x0
    return (m, b)

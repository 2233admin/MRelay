# SPDX-License-Identifier: GPL-3.0-only
import math

def helix(radius, pitch, turns, samples, end_radius):
    """
    Generate points of a tapered helix along the +Z axis.

    Parameters
    ----------
    radius : float
        Starting radius of the helix (must be non‑negative).
    pitch : float
        Vertical distance between successive turns (must be positive).
    turns : float
        Number of turns (must be non‑negative).
    samples : int
        Number of points per full turn (must be positive).
    end_radius : float
        Radius at the top of the helix (must be non‑negative).

    Returns
    -------
    list of tuple
        [(x0, y0, z0), (x1, y1, z1), ...] representing the helix.
    """
    # ---- input validation -------------------------------------------------
    if not isinstance(radius, (int, float)) or radius < 0:
        raise ValueError("radius must be a non‑negative number")
    if not isinstance(pitch, (int, float)) or pitch <= 0:
        raise ValueError("pitch must be a positive number")
    if not isinstance(turns, (int, float)) or turns < 0:
        raise ValueError("turns must be a non‑negative number")
    if not isinstance(samples, int) or samples <= 0:
        raise ValueError("samples must be a positive integer")
    if not isinstance(end_radius, (int, float)) or end_radius < 0:
        raise ValueError("end_radius must be a non‑negative number")

    total_segments = math.ceil(samples * turns)
    if total_segments > 9999:
        raise ValueError("segment count exceeds 9999 limit")
    # -----------------------------------------------------------------------

    points = []
    two_pi = 2.0 * math.pi
    for i in range(total_segments + 1):
        t = i / total_segments if total_segments else 0.0
        current_radius = radius + (end_radius - radius) * t
        angle = t*turns*two_pi
        x = current_radius * math.cos(angle)
        y = current_radius * math.sin(angle)
        z = t*turns*pitch
        points.append((x, y, z))
    return points

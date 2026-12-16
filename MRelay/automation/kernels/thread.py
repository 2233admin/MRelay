# SPDX-License-Identifier: GPL-3.0-only
import math

def thread(radius, pitch, depth, turns, steps):
    # validate inputs
    if not (isinstance(radius, (int, float)) and radius > 0):
        raise ValueError("radius must be a positive number")
    if not (isinstance(pitch, (int, float)) and pitch > 0):
        raise ValueError("pitch must be a positive number")
    if not (isinstance(depth, (int, float)) and depth >= 0):
        raise ValueError("depth must be non‑negative")
    if not (isinstance(turns, int) and turns > 0):
        raise ValueError("turns must be a positive integer")
    if not (isinstance(steps, int) and steps > 0):
        raise ValueError("steps must be a positive integer")

    if steps < 6 or 2*steps*(turns*8+1)>=12000 or depth >= radius:
        raise ValueError("Invalid thread dimensions or triangle budget")
    n_vert=turns*8+1
    segments=steps
    verts=[]
    for i in range(n_vert):
        z=pitch*i/8
        for j in range(segments):
            theta=math.tau*j/segments
            phase=(i/8-j/segments)%1
            r=radius-depth*abs(2*phase-1)
            verts.append((r*math.cos(theta),r*math.sin(theta),z))
    bottom_center = (0.0, 0.0, 0.0)
    top_center = (0.0, 0.0, pitch * turns)
    verts.append(bottom_center)
    verts.append(top_center)
    idx_bottom = len(verts) - 2
    idx_top = len(verts) - 1

    faces = []
    # side quads
    for i in range(n_vert - 1):
        base = i * segments
        next_base = (i + 1) * segments
        for j in range(segments):
            a = base + j
            b = base + (j + 1) % segments
            c = next_base + (j + 1) % segments
            d = next_base + j
            faces.append((a, b, c, d))

    # bottom fan
    for j in range(segments):
        v1 = j
        v2 = (j + 1) % segments
        faces.append((idx_bottom, v2, v1))

    # top fan
    top_start = (n_vert - 1) * segments
    for j in range(segments):
        v1 = top_start + (j + 1) % segments
        v2 = top_start + j
        faces.append((idx_top, v2, v1))

    return verts, faces

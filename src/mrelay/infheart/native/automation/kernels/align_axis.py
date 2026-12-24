# SPDX-License-Identifier: GPL-3.0-only
import math
from mathutils import Vector, Quaternion

def align_axis(axis, start, end):
    """
    Return a normalized Quaternion that rotates the local `axis` vector
    to align with the segment defined by `start` and `end`.

    Parameters
    ----------
    axis : iterable of 3 numbers
        Local axis direction to be aligned.
    start, end : iterable of 3 numbers
        Endpoints of the target segment.

    Returns
    -------
    Quaternion
        Normalized rotation quaternion.
    """
    for name, val in (('axis', axis), ('start', start), ('end', end)):
        if not (isinstance(val, (list, tuple)) and len(val) == 3):
            raise ValueError(f"{name} must be a 3‑component iterable")
    axis_vec = Vector(axis).normalized()
    start_vec = Vector(start)
    end_vec = Vector(end)

    direction = end_vec - start_vec
    if direction.length == 0 or axis_vec.length == 0:
        raise ValueError("start and end points must be distinct")
    target = direction.normalized()

    cross = axis_vec.cross(target)
    dot = axis_vec.dot(target)

    if cross.length < 1e-8:  # axis already parallel or antiparallel to target
        if dot > 0.0:
            return Quaternion()  # identity quaternion
        # 180° rotation about any orthogonal axis
        ortho = Vector((1.0, 0.0, 0.0))
        if abs(axis_vec.dot(ortho)) > 0.99:
            ortho = Vector((0.0, 1.0, 0.0))
        rot_axis = axis_vec.cross(ortho).normalized()
        return Quaternion(rot_axis, math.pi).normalized()

    angle = math.acos(max(min(dot, 1.0), -1.0))
    return Quaternion(cross.normalized(), angle).normalized()

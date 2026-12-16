# SPDX-License-Identifier: GPL-3.0-only
import math

def _cross(a, b):
    return a[0] * b[1] - a[1] * b[0]

def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]

def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1])

def _add(a, b):
    return (a[0] + b[0], a[1] + b[1])

def _scale(v, s):
    return (v[0] * s, v[1] * s)

def _length(v):
    return math.hypot(v[0], v[1])

def _normalize(v):
    l = _length(v)
    if l == 0:
        raise ValueError("Degenerate edge")
    return (v[0] / l, v[1] / l)

def _line_intersection(p, r, q, s):
    """Return intersection of lines p+tr and q+us (t,u scalars). None if parallel."""
    rxs = _cross(r, s)
    if abs(rxs) < 1e-12:
        return None
    t = _cross(_sub(q, p), s) / rxs
    return _add(p, _scale(r, t))

def _check_simple(pts):
    # Sweep by sorted position. Original polygon indices identify adjacent edges only.
    edges=[]
    size=len(pts)
    eps=1e-9
    for i,a in enumerate(pts):
        b=pts[(i+1)%size]
        edges.append((min(a[0],b[0]),max(a[0],b[0]),min(a[1],b[1]),max(a[1],b[1]),i,a,b))
    edges.sort()
    def separated(a,b,c,d):
        ab=_sub(b,a)
        x=_cross(ab,_sub(c,a))
        y=_cross(ab,_sub(d,a))
        tol=eps*_length(ab)
        return min(x,y)>tol or max(x,y)<-tol
    for k,(_,hi,loy,hiy,i,a,b) in enumerate(edges):
        for j in range(k+1,size):
            x,_,low,high,index,c,d=edges[j]
            if x>hi+eps:
                break
            if low>hiy+eps or high<loy-eps or abs(i-index) in (1,size-1):
                continue
            if not (separated(a,b,c,d) or separated(c,d,a,b)):
                raise ValueError('Contour touches or crosses itself')


def offset(points, distance):
    """
    Return outward offset polygon of a simple CCW polygon.
    points: iterable of (x, y) tuples, at least 3, not repeated.
    distance: positive outward, negative inward.
    Raises ValueError for invalid input or collapsed result.
    """
    if not math.isfinite(distance): raise ValueError("Non-finite distance")
    pts = list(points)
    if len(pts) < 3:
        raise ValueError("At least three points required")
    # verify numeric tuples
    for p in pts:
        if not (isinstance(p, (list, tuple)) and len(p) == 2):
            raise ValueError("Points must be 2‑element tuples")
    # signed area to ensure CCW
    area = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        area += x1 * y2 - x2 * y1
    if area <= 0:
        raise ValueError("Polygon must be CCW and non‑degenerate")
    if not all(math.isfinite(c) for p in pts for c in p):
        raise ValueError("Nonfinite contour")
    _check_simple(pts)
    # compute offset vertices
    result = []
    for i in range(n):
        p_prev = pts[i - 1]
        p_curr = pts[i]
        p_next = pts[(i + 1) % n]
        e1 = _sub(p_curr, p_prev)
        e2 = _sub(p_next, p_curr)
        n1 = _normalize((e1[1], -e1[0]))  # outward normal
        n2 = _normalize((e2[1], -e2[0]))
        a_pt = _add(p_prev, _scale(n1, distance))
        b_pt = _add(p_curr, _scale(n2, distance))
        inter = _line_intersection(a_pt, e1, b_pt, e2)
        if inter is None:
            if _dot(e1,e2)<=0:
                raise ValueError("Contour reverses at vertex")
            inter=b_pt
        result.append(inter)
    # check for collapsed vertices
    for i in range(n):
        if _dot(_sub(result[i],result[(i+1)%n]), _sub(pts[i],pts[(i+1)%n])) <= 1e-12:
            raise ValueError("Offset distance too large, collapses edges")
    # final orientation sanity
    final_area = 0.0
    for i in range(n):
        x1, y1 = result[i]
        x2, y2 = result[(i + 1) % n]
        final_area += x1 * y2 - x2 * y1
    if final_area <= 0:
        raise ValueError("Offset produced inverted polygon")
    _check_simple(result)
    return [tuple(v) for v in result]

def wedge(length, width, height, tip_height):
    """
    Create a wedge geometry.
    Parameters:
        length (float): size along the X axis, must be > 0.
        width (float): size along the Y axis, must be > 0.
        height (float): maximum Z height at the negative X side, must be > 0.
        tip_height (float): Z height at the positive X side, must be > 0.
    Returns:
        (vertices, faces): tuple where vertices is a tuple of (x, y, z) positions,
        and faces is a tuple of index tuples defining polygonal faces with outward
        winding order.
    """
    # Validate inputs
    if not (length > 0 and width > 0 and height > 0 and tip_height > 0):
        raise ValueError("All dimensions must be positive numbers")

    lx = length * 0.5
    wy = width * 0.5

    # Bottom vertices (z = 0)
    v0 = (-lx, -wy, 0.0)
    v1 = ( lx, -wy, 0.0)
    v2 = ( lx,  wy, 0.0)
    v3 = (-lx,  wy, 0.0)

    # Top vertices (slanted along X)
    v4 = (-lx, -wy, float(height))
    v5 = (-lx,  wy, float(height))
    v6 = ( lx,  wy, float(tip_height))
    v7 = ( lx, -wy, float(tip_height))

    vertices = (v0, v1, v2, v3, v4, v5, v6, v7)

    # Define faces with outward winding (counter‑clockwise when seen from outside)
    faces = (
        (0, 3, 2, 1),      # bottom
        (4, 7, 6, 5),      # top
        (0, 4, 5, 3),      # -X side
        (1, 2, 6, 7),      # +X side
        (0, 1, 7, 4),      # -Y side
        (3, 5, 6, 2),      # +Y side
    )

    return vertices, faces

def through(vertices, center, direction, margin):
    if not isinstance(vertices, (list, tuple)) or not vertices:
        raise ValueError("vertices must be a non‑empty list of (x,y,z) tuples")
    for v in vertices:
        if not (isinstance(v, (list, tuple)) and len(v) == 3):
            raise ValueError("each vertex must be a 3‑tuple")
    if not (isinstance(center, (list, tuple)) and len(center) == 3):
        raise ValueError("center must be a 3‑tuple")
    if not (isinstance(direction, (list, tuple)) and len(direction) == 3):
        raise ValueError("direction must be a 3‑tuple")
    if not isinstance(margin, (int, float)):
        raise ValueError("margin must be numeric")
    dx, dy, dz = direction
    norm = math.sqrt(dx*dx + dy*dy + dz*dz)
    if norm == 0:
        raise ValueError("direction vector cannot be zero")
    ux, uy, uz = dx/norm, dy/norm, dz/norm
    max_proj = 0.0
    cx, cy, cz = center
    for vx, vy, vz in vertices:
        px, py, pz = vx - cx, vy - cy, vz - cz
        proj = px*ux + py*uy + pz*uz
        if proj > max_proj:
            max_proj = proj
    return max_proj + margin
def smooth(values, passes):
    """1‑D scalar smoothing of an open path using [1,2,1] stencil; endpoints unchanged."""
    if not isinstance(values, (list, tuple)):
        raise ValueError("values must be a list or tuple")
    if not isinstance(passes, int) or passes < 0:
        raise ValueError("passes must be a non‑negative integer")
    vals = list(values)
    n = len(vals)
    if n < 3:
        return tuple(vals)
    for _ in range(passes):
        new = vals[:]
        for i in range(1, n - 1):
            new[i] = (vals[i - 1] + 2 * vals[i] + vals[i + 1]) / 4.0
        vals = new
    return tuple(vals)

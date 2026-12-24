# SPDX-License-Identifier: GPL-3.0-only
"""Compile bounded JSON part descriptions directly into closed Blender meshes.

Lofts use horizontal rings, strands parallel-transport their transverse axes,
and outlines are simple XZ silhouettes extruded symmetrically about y.
Coordinates are in asset space. A mirrored copy gets the suffix ".mirror".
"""
import math
import re

import bpy
from mathutils import Vector

_ID = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,47}")
_RGB = re.compile(r"#[0-9A-Fa-f]{6}")
_COMMON = {"id", "kind", "material", "part", "mirror", "mirror_part", "smooth"}
_MAX_TRIANGLES = 11_999


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _scalar(value, positive=False):
    lower = .00001 if positive else -1000
    _require(type(value) in (float, int) and lower <= value <= 1000,
             "Expected a finite number in the permitted coordinate or size range")
    return float(value)


def _label(value):
    _require(type(value) is str and 0 < len(value) <= 63 and value.isprintable()
             and value.strip() == value and len(value.encode("utf8")) <= 63,
             "Expected a nonempty short, printable name")
    return value


def _check_palette(palette):
    _require(type(palette) is dict and 1 <= len(palette) <= 256, "Invalid palette")
    for key, value in palette.items():
        _label(key)
        _require(type(value) is str and len(value) == 7 and _RGB.fullmatch(value),
                 "Expected #RRGGBB palette values")


def _outline(spec):
    points = spec.get("points")
    _require(type(points) is list and 3 <= len(points) <= 128, "Expected 3 to 128 XZ points")
    coords = []
    for p in points:
        _require(type(p) is list and len(p) == 2, "Each outline point requires [x,z]")
        coords.append(tuple(map(_scalar, p)))
    _require(len(set(coords)) == len(coords), "Outline points must not repeat")
    y = _scalar(spec.get("y", 0))
    half = _scalar(spec.get("thickness"), True) / 2

    def turn(a, b, c):
        return (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])

    edges = list(zip(coords, coords[1:] + coords[:1]))
    for i, (a, b) in enumerate(edges):
        _require(abs(turn(coords[i-1], a, b)) > 1e-13,
                 "Remove collinear vertices or folds in the outline")
        for j in range(i+2, len(edges)):
            if i == 0 and j == len(edges)-1:
                continue
            c, d = edges[j]
            if any(max(a[k], b[k]) < min(c[k], d[k]) or
                   min(a[k], b[k]) > max(c[k], d[k]) for k in (0,1)):
                continue
            _require(turn(a,b,c)*turn(a,b,d) > 0 or turn(c,d,a)*turn(c,d,b) > 0,
                     "Outline crosses or touches itself")
    # Clockwise XZ ordering has a +Y normal.
    if sum(a[0]*b[1]-a[1]*b[0] for a,b in edges) > 0:
        coords.reverse()
    return [[(x, at, z) for x,z in coords] for at in (y-half, y+half)]


def _frames(centers):
    """Parallel transport avoids a roll discontinuity near vertical tangents."""
    tangents = []
    for a,b in zip(centers, centers[1:]):
        segment = b-a
        _require(segment.length > 1e-7, "Adjacent strand centers must be distinct")
        tangents.append(segment.normalized())
    previous = tangents[0]
    axis = Vector((1,0,0)) if abs(previous.x) < .95 else Vector((0,1,0))
    u = (axis-previous*previous.dot(axis)).normalized()
    for i in range(len(centers)):
        a = tangents[max(0, i-1)]
        b = tangents[min(i, len(tangents)-1)]
        _require(a.dot(b) > -.99999, "Strand reverses direction at a ring")
        tangent = (a+b).normalized()
        u = previous.rotation_difference(tangent) @ u
        v = tangent.cross(u).normalized()
        u = v.cross(tangent).normalized()
        yield u,v
        previous = tangent


def _sections(spec, sides):
    rows = spec["rings"]
    centers, sizes = [], []
    for item in rows:
        _require(type(item) is list and len(item) == 5,
                 "Each ring requires [cx,cy,z,rx,ry]")
        centers.append(Vector(tuple(map(_scalar, item[:3]))))
        sizes.append((_scalar(item[3], True), _scalar(item[4], True)))
    if spec["kind"] == "loft":
        _require(all(a.z < b.z for a,b in zip(centers, centers[1:])),
                 "Loft rings require strictly increasing heights")
        frames = [(Vector((1,0,0)), Vector((0,1,0)))] * len(rows)
    else:
        frames = _frames(centers)
    unit = [(math.cos(math.tau*j/sides), math.sin(math.tau*j/sides)) for j in range(sides)]
    return [[tuple(center + u*(rx*x) + v*(ry*y)) for x,y in unit]
            for center, (rx,ry), (u,v) in zip(centers, sizes, frames, strict=True)]


def _compile(parts, palette):
    _check_palette(palette)
    _require(type(parts) is list and 1 <= len(parts) <= 256, "Expected 1 to 256 parts")
    ids = set()
    total = 0
    for spec in parts:
        _require(type(spec) is dict and len(spec) <= 10, "Invalid part record")
        name = spec.get("id")
        _require(type(name) is str and _ID.fullmatch(name), "Invalid part id")
        kind = spec.get("kind")
        _require(kind in ("loft", "strand", "outline"), "Unknown part kind")
        allowed = {"points", "y", "thickness"} if kind == "outline" else {"rings", "sides"}
        _require(not spec.keys()-_COMMON-allowed, "Unknown field for " + name)
        material = _label(spec.get("material"))
        _require(material in palette, "Unknown part material")
        part = _label(spec.get("part", "root"))
        mirror = spec.get("mirror", False)
        smooth = spec.get("smooth", kind != "outline")
        _require(type(mirror) is bool and type(smooth) is bool, "Expected boolean switches")
        _require(mirror or "mirror_part" not in spec, "mirror_part requires mirror=true")
        copies = [(name, part, 1)]
        if mirror:
            copies.append((name+".mirror", _label(spec.get("mirror_part", part)), -1))
        for identifier, _, _ in copies:
            _require(identifier not in ids, "Duplicate design id " + identifier)
            ids.add(identifier)
        if kind == "outline":
            rings = _outline(spec)
            sides = len(rings[0])
            count = 2
        else:
            raw = spec.get("rings")
            sides = spec.get("sides", 12)
            _require(type(raw) is list and 2 <= len(raw) <= 96, "Expected 2 to 96 rings")
            _require(type(sides) is int and 3 <= sides <= 48, "Expected 3 to 48 sides")
            count = len(raw)
        total += (2 * sides * count - 4) * len(copies)
        _require(total <= _MAX_TRIANGLES, "Part compilation budget exceeded")
        if kind != "outline":
            rings = _sections(spec, sides)
        faces = [tuple(reversed(range(sides)))]
        for row in range(count-1):
            for col in range(sides):
                a = row*sides+col
                b = row*sides+(col+1)%sides
                faces.append((a,b,b+sides,a+sides))
        faces.append(tuple(range((count-1)*sides, count*sides)))
        for identifier, bone, sign in copies:
            verts = [(sign*x,y,z) for ring in rings for x,y,z in ring]
            winding = faces if sign == 1 else [face[::-1] for face in faces]
            yield identifier, bone, material, smooth, verts, winding


def build_parts(collection, parts, palette):
    """Validate the entire plan before creating objects; undo allocations on failure."""
    planned = list(_compile(parts, palette))
    meshes, objects, materials = [], [], {}
    try:
        for identifier, bone, key, smooth, verts, faces in planned:
            mesh = bpy.data.meshes.new(identifier)
            meshes.append(mesh)
            mesh.from_pydata(verts, [], faces)
            mesh.update()
            mesh.calc_loop_triangles()
            _require(len(mesh.loop_triangles) == 2*len(verts)-4 and
                     all(t.area > 0 for t in mesh.loop_triangles),
                     "Degenerate triangles in " + identifier)
            if key not in materials:
                mat = materials[key] = bpy.data.materials.new(key)
                rgb = [c/255 for c in bytes.fromhex(palette[key][1:])]
                color = tuple(c/12.92 if c<=.04045 else ((c+.055)/1.055)**2.4 for c in rgb)+(1.,)
                mat.diffuse_color = color
                mat.use_nodes = True
                node = next(n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
                node.inputs["Base Color"].default_value = color
                node.inputs["Roughness"].default_value = .72
            mesh.materials.append(materials[key])
            if smooth:
                for face in mesh.polygons:
                    face.use_smooth = 0 < face.index < len(faces)-1
            obj = bpy.data.objects.new(identifier, mesh)
            objects.append(obj)
            obj["part"] = bone
            obj["design_id"] = identifier
        for obj in objects:
            collection.objects.link(obj)
        return objects
    except Exception:
        for obj in objects:
            bpy.data.objects.remove(obj, do_unlink=True)
        for mesh in meshes:
            bpy.data.meshes.remove(mesh)
        for mat in materials.values():
            bpy.data.materials.remove(mat)
        raise

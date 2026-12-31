# SPDX-License-Identifier: GPL-3.0-only
"""A body by its anatomy: measure any body that stands in an A pose, and lead a finished one to a drawing."""

from __future__ import annotations

import json

import bmesh
import bpy
import numpy as np

from ..core.ops import REGISTRY, Operation, Param, Result
from . import anatomy, basefit, bodyread
from .figure_ops import _need, _read, seated
from .ops import ASSETS
from .ops import _drawing as drawing


def _mesh(name):
    """(object, points, faces) of a body: its feet on 0, its middle on x = 0, the face towards -y."""
    obj = bpy.data.objects.get(name)
    if obj is None or obj.type != "MESH":
        raise ValueError(f"场景里没有叫 {name} 的网格")
    mesh = obj.data
    p = np.empty(3 * len(mesh.vertices))
    mesh.vertices.foreach_get("co", p)
    turn = np.array(obj.matrix_world)
    p = p.reshape(-1, 3) @ turn[:3, :3].T + turn[:3, 3]
    if all(len(f.vertices) == 4 for f in mesh.polygons):
        faces = np.empty(4 * len(mesh.polygons), int)
        mesh.polygons.foreach_get("vertices", faces)
        faces = faces.reshape(-1, 4)
    else:
        mesh.calc_loop_triangles()
        faces = np.empty(3 * len(mesh.loop_triangles), int)
        mesh.loop_triangles.foreach_get("vertices", faces)
        faces = faces.reshape(-1, 3)
    p -= [(p[:, 0].max() + p[:, 0].min()) / 2, 0, p[:, 2].min()]
    return obj, p, faces


def _report(p, faces):
    """What the gauge and the tape say about a body, with what no person has."""
    p, joints, angle = anatomy.standing(p, faces)
    people, style, joints = anatomy.build(p, faces, joints)
    known = json.loads((ASSETS / "anatomy.json").read_text(encoding="utf-8"))["ranges"]
    odd = anatomy.odd(people, known)
    return {
        "ratios": {k: round(float(v), 3) for k, v in people.items()},
        "odd": odd,
        "style": {k: round(v, 3) for k, v in style.items()},
        "tape_cm": anatomy.card(p, faces, joints),
        "joints": joints,
        "pose": ["A", "T"][angle >= 70],
        "arm_angle": round(angle, 1),
    }


def _gauge(ctx, v):
    _, p, faces = _mesh(v["object"])
    p, faces, bare = anatomy.headed(*anatomy.welded(p, faces))
    told = _report(p, faces)
    if bare:  # the head is a stand-in: what is said by it would be made up
        for k in ("heads tall", "crotch / chin", "shoulder / head", "hand / head"):
            told["style"].pop(k, None)
    text = "全部在真人范围内" if not told["odd"] else "超出真人范围：" + "、".join(told["odd"])
    return Result(True, f"量了 {len(told['ratios'])} 个比例，{text}", told)


def _open_neck(obj):
    """The open edge at the neck of a head, both halves, and [half width, depth] of the head, in the world."""
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.transform(obj.matrix_world)
    try:
        half = min(v.co.x for v in bm.verts) > -1e-4
        middle = lambda v: half and abs(v.co.x) < 1e-5  # noqa: E731
        links = {}
        for e in bm.edges:
            if e.is_boundary and not all(middle(v) for v in e.verts):
                a, b = e.verts
                links.setdefault(a, []).append(b)
                links.setdefault(b, []).append(a)
        if not links:
            raise ValueError(f"{obj.name} 的脖子没有开口，接不上身体")
        edge, more = set(), [min(links, key=lambda v: v.co.z)]
        while more:
            v = more.pop()
            if v not in edge:
                edge.add(v)
                more += links[v]
        rim = np.array([v.co for v in edge])
        p = np.array([v.co for v in bm.verts])
    finally:
        bm.free()
    if half:
        rim = np.vstack([rim, rim[rim[:, 0] > 1e-5] * [-1, 1, 1]])
    return rim, [float(np.abs(p[:, 0]).max()), float(np.ptp(p[:, 1]))]


def _fit(ctx, v):
    told = _read(v["reading"])
    sheet, front, side = _need(told, ("sheet", "front", "side"), "reading")
    if told.get("seat"):
        unit, ground = _need(told, ("unit", "ground"), "reading")
        face = _need(told, ("face",), "reading")[0]
        seat = seated(
            _read(face) if isinstance(face, str) else face, {"sheet": sheet, "front": front} | told["seat"]
        )
        crown, height = seat["crown"], (ground - seat["crown"]) * unit
        told["head_half"] = seat["half"] * unit
    else:
        crown, height = _need(told, ("crown", "height"), "reading")
    base, p, faces = _mesh(v["object"])
    p, faces, bare = anatomy.headed(*anatomy.welded(p, faces))
    if bare and not v["head"]:
        raise ValueError(f"{v['object']} 没有头：先用 character.figure_make 照图做头，再把它的名字填进 head")
    p, joints, _ = anatomy.standing(p, faces)
    picture, _ = bodyread.let_down(drawing(sheet), front)
    seen = bodyread.read(picture, front, side, crown, height)
    head = rim = None
    if v["head"]:
        obj = bpy.data.objects.get(v["head"])
        if obj is None or obj.type != "MESH":
            raise ValueError(f"场景里没有叫 {v['head']} 的头")
        rim, (wide, deep) = _open_neck(obj)
        head = [told.get("head_half", wide), deep]
    points, want, off = basefit.fit(p, faces, joints, seen, head=head)
    report = _report(points, faces)
    broken = basefit.harmed(p, points, faces, joints)
    if v["pose"] == "T":
        points, want = anatomy.lifted(points, faces, want | {"armpit": report["joints"]["armpit"]}, 90)
    if rim is not None:
        middle = rim.mean(0)
        rim[:, :2] = middle[:2] + 0.97 * (rim[:, :2] - middle[:2])  # it ends inside the neck of the head
        rim[:, 2] += 0.012
        z = joints["neck"][2]
        points, faces = basefit.headless(p, faces, joints, points, rim, 1.0057 * z, 1.023 * z)
    name = f"{v['label']}{'.' if v['label'] else ''}Doll.Body"
    old = bpy.data.objects.get(name)
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], faces.tolist())
    mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    if old is not None:
        for material in old.data.materials:
            mesh.materials.append(material)
        old.modifiers.clear()
        old.matrix_world.identity()
        old.data = mesh
        body = old
    else:
        body = bpy.data.objects.new(name, mesh)
        ctx.scene.collection.objects.link(body)
    smooth = body.modifiers.new("Smooth", "SUBSURF")
    smooth.levels = smooth.render_levels = 1
    want = {k: [float(x) for x in q] for k, q in want.items() if k not in ("crotch", "armpit")}
    if rim is not None:
        want["neck"] = [0.0, want["neck"][1], want["neck"][2]]
    body["mrelay_joints"] = json.dumps(want)
    base.hide_render = True
    base.hide_set(True)
    changed = off.pop("changed")
    text = f"正面平均差 {off['front view'][0]} mm，侧面 {off['side view'][0]} mm"
    if changed:
        text += f"；{len(changed)} 处画得不合人体，按人体改了"
    if sum(broken.values()) > 40:
        text += (
            "；网格折坏了：" + "、".join(f"{k} {n} 处" for k, n in broken.items()) + "，先看关节认得对不对"
        )
    return Result(
        True, text, {"object": body.name, "off_mm": off, "changed": changed, "folded": broken, **report}
    )


REGISTRY.add(
    Operation(
        id="character.body_gauge",
        label="给身体量体",
        description="Measure any body that stands facing -Y with its arms in an A or a T (a T is let down for it): finds its joints by itself, then the ratios of its "
        "parts (elbow to upper arm, foot to shin, ...), its girths and lengths with a tape over the surface, in cm. odd names "
        "every ratio that no person has, with the range of five bodies measured. Run it after every change of a body.",
        params=(Param("object", "str", "身体的网格", required=True),),
        run=_gauge,
        effect="readonly",
    )
)
REGISTRY.add(
    Operation(
        id="character.body_fit",
        label="照图改素体",
        description="Lead a finished body in an A or a T pose (quads or triangles; one that ends in an open neck needs `head`; for one the CC0 female body of the Blender Studio "
        "Human Base Meshes) to a drawing: only its points move, so edge flow, hands and feet stay. reading is a JSON file in "
        "the project: sheet (picture of the figure in a plain tight suit, no clothes, arms in an A or a T), front and side (boxes [left, "
        "top, right, bottom] of these views; in the side view she faces the left), crown (row of the top of the skull "
        "without hair), height (metres up to there). Contours and joints are read from the picture. What no body can have (a "
        "thin joint, a short foot, a neck too thin for the head) follows anatomy instead and is listed in changed. pose T lifts the arms of the result as people "
        "do, collar bone and all, which is easier to bind. With "
        "head, a head of character.figure_make, the body ends in its neck. Makes or replaces Doll.Body.",
        params=(
            Param("object", "str", "素体的网格", required=True),
            Param("reading", "path", "图和两个视图的框 JSON", required=True),
            Param("head", "str", "要接上的头，空着就留素体自己的头", default=""),
            Param("pose", "str", "交付的站姿：A 或 T", default="A", choices=("A", "T")),
            Param("label", "str", "名字前缀", default=""),
        ),
        run=_fit,
        effect="undoable",
    )
)

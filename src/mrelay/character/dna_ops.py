# SPDX-License-Identifier: GPL-3.0-only
"""MetaHuman DNA in and out through Epic's own OpenRigLogic modules (`dna`, `riglogic`), shipped as a wheel."""

from __future__ import annotations

import json

import bpy
import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result, project_path
from . import metahuman
from .ops import _LABEL, _parts


def _modules():
    try:
        import dna
        import riglogic
    except ImportError as error:
        raise ValueError(
            "这个平台没有 OpenRigLogic 组件，用 python tools/build_openriglogic.py 编译"
        ) from error
    return dna, riglogic


def _checked(dna, what):
    if not dna.Status.isOk():
        raise ValueError(f"{what}：{dna.Status.get().message}")


def _open(dna, path):
    stream = dna.FileStream(str(path), dna.FileStream.AccessMode_Read, dna.FileStream.OpenMode_Binary)
    reader = dna.BinaryStreamReader(stream, dna.DataLayer_All)
    reader.read()
    _checked(dna, "读不了这个 DNA")
    return reader


def _to_dna(points, scale):
    """Blender (X left, -Y front, Z up) to MetaHuman (X left, Y up, Z front), in centimeters."""
    points = np.asarray(points, float)
    return np.column_stack([points[:, 0], points[:, 2], -points[:, 1]]) * scale


def _surface(ctx, obj, rig, order):
    """The finished surface in world space: points, normals, faces, uvs, influences and shape key offsets."""
    keys = obj.data.shape_keys.key_blocks[1:] if obj.data.shape_keys else []
    shown = [(m, m.show_viewport) for m in obj.modifiers if m.type == "ARMATURE"]
    before = [(k, k.value) for k in keys]

    def points(mesh):
        co = np.empty(len(mesh.vertices) * 3, np.float32)
        mesh.vertices.foreach_get("co", co)
        world = np.array(obj.matrix_world)
        return co.reshape(-1, 3) @ world[:3, :3].T + world[:3, 3]

    def evaluated():
        ctx.view_layer.update()
        return obj.evaluated_get(ctx.evaluated_depsgraph_get())

    try:
        for modifier, _ in shown:
            modifier.show_viewport = False
        for key in keys:
            key.value = 0
        source = evaluated()
        mesh = source.to_mesh()
        rest = points(mesh)
        turn = np.array(obj.matrix_world.to_3x3().inverted().transposed())
        normals = np.array([v.normal for v in mesh.vertices]) @ turn.T
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-9)
        layer = mesh.uv_layers.active
        uvs = [tuple(d.uv) for d in layer.data] if layer else [(0.0, 0.0)] * len(mesh.loops)
        corners = [loop.vertex_index for loop in mesh.loops]
        faces = [list(p.loop_indices) for p in mesh.polygons]
        if obj.matrix_world.is_negative:
            faces = [f[::-1] for f in faces]
        if obj.parent_type == "BONE" and obj.parent == rig:
            influences = [[(order[obj.parent_bone], 1.0)]] * len(rest)
        else:
            groups = {g.index: order[g.name] for g in obj.vertex_groups if g.name in order}
            influences = []
            for vertex in mesh.vertices:
                have = [
                    (groups[g.group], g.weight) for g in vertex.groups if g.group in groups and g.weight > 0
                ]
                have = sorted(have, key=lambda x: -x[1])[: metahuman.MAX_INFLUENCES]
                total = sum(w for _, w in have)
                influences.append([(j, w / total) for j, w in have])
        source.to_mesh_clear()
        if not all(influences):
            raise ValueError(f"{obj.name} 有没绑到骨骼的点，先用 character.rig 绑定")
        offsets = {}
        for key in keys:
            key.value = 1
            source = evaluated()
            offsets[key.name] = points(source.to_mesh()) - rest
            source.to_mesh_clear()
            key.value = 0
    finally:
        for key, value in before:
            key.value = value
        for modifier, value in shown:
            modifier.show_viewport = value
        ctx.view_layer.update()
    return rest, normals, corners, faces, uvs, influences, offsets


def _export(ctx, v):
    dna, _ = _modules()
    parts, start = _parts(ctx, v["label"])
    rig = bpy.data.objects.get(f"{start}Doll.Rig")
    if rig is None:
        raise ValueError("先用 character.rig 绑定")
    bones = list(rig.data.bones)  # parents come first
    if "pelvis" not in {b.name for b in bones}:
        raise ValueError("这副骨架是旧命名；重新绑定，character.rig 的 names 选 metahuman")
    path = project_path(v["path"], prefs.project_root())
    if path.suffix.lower() != ".dna":
        raise ValueError("文件名以 .dna 结尾")
    order = {b.name: i for i, b in enumerate(bones)}
    scale = 100 * ctx.scene.unit_settings.scale_length
    at = _to_dna([rig.matrix_world @ b.head_local for b in bones], scale)
    above = [order[b.parent.name] if b.parent else i for i, b in enumerate(bones)]
    local = [at[i] - at[p] if p != i else at[i] for i, p in enumerate(above)]

    path.parent.mkdir(parents=True, exist_ok=True)
    stream = dna.FileStream(str(path), dna.FileStream.AccessMode_Write, dna.FileStream.OpenMode_Binary)
    out = dna.BinaryStreamWriter(stream)
    out.setName(v["label"] or "Doll")
    out.setTranslationUnit(dna.TranslationUnit_cm)
    out.setRotationUnit(dna.RotationUnit_degrees)
    axes = dna.CoordinateSystem()
    axes.x, axes.y, axes.z = dna.Direction_left, dna.Direction_up, dna.Direction_front
    out.setCoordinateSystem(axes)
    out.setLODCount(1)
    out.setDBMaxLOD(0)
    for i, bone in enumerate(bones):
        out.setJointName(i, bone.name)
    out.setJointHierarchy(above)
    out.setNeutralJointTranslations([[float(x) for x in p] for p in local])
    out.setNeutralJointRotations([[0.0, 0.0, 0.0]] * len(bones))
    out.setJointIndices(0, list(range(len(bones))))
    out.setLODJointMapping(0, 0)

    controls, targets = [], 0  # one channel per control, in the same order
    pairs = []
    meshes = [o for o in parts.values() if not o.hide_render]
    for m, obj in enumerate(meshes):
        rest, normals, corners, faces, uvs, influences, offsets = _surface(ctx, obj, rig, order)
        out.setMeshName(m, f"{obj.name[len(start) :]}_lod0_mesh")
        out.setVertexPositions(m, _to_dna(rest, scale).tolist())
        out.setVertexNormals(m, _to_dna(normals, 1).tolist())
        out.setVertexTextureCoordinates(m, [list(map(float, uv)) for uv in uvs])
        out.setVertexLayouts(m, [[c, i, c] for i, c in enumerate(corners)])
        for f in range(len(faces) - 1, -1, -1):  # last first, so the array is sized once
            out.setFaceVertexLayoutIndices(m, f, faces[f])
        out.setMaximumInfluencePerVertex(m, max(len(x) for x in influences))
        for i in range(len(influences) - 1, -1, -1):
            out.setSkinWeightsJointIndices(m, i, [j for j, _ in influences[i]])
            out.setSkinWeightsValues(m, i, [w for _, w in influences[i]])
        target = 0
        for key, offset in offsets.items():
            for control, side in metahuman.controls(key):
                # The middle belongs half to each side, so both together give the whole key.
                share = (
                    1.0
                    if side == 0
                    else np.where(
                        rest[:, 0] * side > 1e-6, 1.0, np.where(np.abs(rest[:, 0]) <= 1e-6, 0.5, 0.0)
                    )
                )
                moved = offset * np.reshape(share, (-1, 1))
                used = np.nonzero(np.linalg.norm(moved, axis=1) > 1e-7)[0]
                if not len(used):
                    continue
                if control not in controls:
                    controls.append(control)
                channel = controls.index(control)
                out.setBlendShapeChannelIndex(m, target, channel)
                out.setBlendShapeTargetDeltas(m, target, _to_dna(moved[used], scale).tolist())
                out.setBlendShapeTargetVertexIndices(m, target, used.tolist())
                pairs.append((m, channel))
                target += 1
        targets += target
    out.setMeshIndices(0, list(range(len(meshes))))
    out.setLODMeshMapping(0, 0)
    for i, (m, channel) in enumerate(pairs):
        out.setMeshBlendShapeChannelMapping(i, m, channel)
    for i, control in enumerate(controls):
        out.setRawControlName(i, control)
        out.setBlendShapeChannelName(i, control.removeprefix(metahuman.PREFIX))
    every = list(range(len(controls)))
    out.setBlendShapeChannelIndices(0, every)
    out.setLODBlendShapeChannelMapping(0, 0)
    out.setBlendShapeChannelLODs([len(controls)])
    out.setBlendShapeChannelInputIndices(every)
    out.setBlendShapeChannelOutputIndices(every)
    out.setAnimatedMapLODs([0])
    out.setJointRowCount(len(bones) * 9)
    out.setJointColumnCount(len(controls))
    out.write()
    _checked(dna, "写不了 DNA")
    known = {metahuman.PREFIX + n for pair in metahuman.CONTROLS.values() for n, _ in pair}
    extra = [c for c in controls if c not in known]
    message = f"{path.name}：{len(bones)} 个关节，{len(meshes)} 件网格，{len(controls)} 个表情控制"
    if extra:
        message += f"；不在标准里的控制 {'、'.join(extra)}"
    return Result(True, message, {"path": str(path), "joints": len(bones), "meshes": len(meshes), "controls": controls,
                                  "targets": targets, "nonstandard": extra})  # fmt: skip


def _read(ctx, v):
    dna, riglogic = _modules()
    path = project_path(v["path"], prefs.project_root())
    if not path.is_file():
        raise ValueError(f"没有文件 {path}")
    reader = _open(dna, path)
    joints = [reader.getJointName(i) for i in range(reader.getJointCount())]
    controls = [reader.getRawControlName(i) for i in range(reader.getRawControlCount())]
    channels = [reader.getBlendShapeChannelName(i) for i in range(reader.getBlendShapeChannelCount())]
    out = {
        "name": reader.getName(), "lods": reader.getLODCount(), "joints": joints, "controls": controls, "channels": channels,
        "meshes": [reader.getMeshName(i) for i in range(reader.getMeshCount())],
    }  # fmt: skip
    message = f"{path.name}：{len(joints)} 个关节，{len(out['meshes'])} 件网格，{len(controls)} 个表情控制"
    try:
        wanted = json.loads(v["controls"])
        assert isinstance(wanted, dict)
        wanted = {k if k in controls else metahuman.PREFIX + k: float(x) for k, x in wanted.items()}
    except (ValueError, TypeError, AssertionError):
        raise ValueError('controls 是 {"jawOpen": 1}') from None
    if unknown := sorted(set(wanted) - set(controls)):
        raise ValueError(f"没有控制 {unknown}")
    if wanted:
        solver = riglogic.RigLogic(reader)
        pose = riglogic.RigInstance(solver)
        for name, value in wanted.items():
            pose.setRawControl(controls.index(name), value)
        solver.calculate(pose)
        shapes = zip(channels, pose.getBlendShapeOutputs(), strict=False)
        out["shapes"] = {n: round(x, 6) for n, x in shapes if abs(x) > 1e-6}
        step = len(moves := list(pose.getJointOutputs())) // max(1, len(joints))
        moved = {n: moves[i * step : (i + 1) * step] for i, n in enumerate(joints)}
        out["moved"] = {
            n: [round(x, 5) for x in m] for n, m in moved.items() if any(abs(x) > 1e-6 for x in m)
        }
        message += f"；RigLogic 动了 {len(out['shapes'])} 个形态键、{len(out['moved'])} 个关节"
    return Result(True, message, out)


REGISTRY.add(
    Operation(
        id="character.dna_export",
        label="导出 DNA",
        description="Write the bound doll as a MetaHuman DNA file: joints, finished meshes, skin weights, and shape keys "
        "driven by CTRL_expressions controls through RigLogic. Bind with character.rig names=metahuman first.",
        params=(Param("path", "path", "项目内的 .dna 文件", required=True), _LABEL),
        run=_export,
        effect="writes_files",
    )
)
REGISTRY.add(
    Operation(
        id="character.dna_read",
        label="读取 DNA",
        description="List the joints, meshes and controls of a MetaHuman DNA file. With controls, run Epic's RigLogic on "
        'those values, e.g. {"jawOpen":1}, and report which shapes and joints move.',
        params=(
            Param("path", "path", "项目内的 .dna 文件", required=True),
            Param("controls", "str", '表情控制的值 {"jawOpen":1}', default="{}"),
        ),
        run=_read,
    )
)

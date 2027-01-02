# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""Eyes for a game, made from the layers of the drawing."""

from __future__ import annotations

import json

import bpy
import numpy as np

from ..blender import prefs
from ..core.ops import REGISTRY, Operation, Param, Result
from ..vision import photo
from . import checks, eyes, steps, walk, wires, wires_ops
from .ops import _folder

TAG = {"eyewhite": "eyewhite", "iris": "iris", "highlight": "iris", "lashup": "lashup", "lashlow": "lashlow"}
SHADE = (0.12, 0.09, 0.16, 0.22)


def _material(name, image):
    made = bpy.data.materials.new(name)
    tree = made.node_tree
    tree.nodes.clear()
    out, mix = tree.nodes.new("ShaderNodeOutputMaterial"), tree.nodes.new("ShaderNodeMixShader")
    clear, colour = tree.nodes.new("ShaderNodeBsdfTransparent"), tree.nodes.new("ShaderNodeEmission")
    tree.links.new(clear.outputs[0], mix.inputs[1])
    tree.links.new(colour.outputs[0], mix.inputs[2])
    tree.links.new(mix.outputs[0], out.inputs["Surface"])
    if image is None:
        colour.inputs["Color"].default_value = (*SHADE[:3], 1)
        mix.inputs[0].default_value = SHADE[3]
        made.diffuse_color = SHADE
    else:
        shown = tree.nodes.new("ShaderNodeTexImage")
        shown.image, shown.extension = image, "CLIP"
        tree.links.new(shown.outputs["Color"], colour.inputs["Color"])
        tree.links.new(shown.outputs["Alpha"], mix.inputs[0])
    return made


def _sheet(name, points, quads, places, size, material):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points.tolist(), [], quads)
    uv = mesh.uv_layers.new(name="UVMap")
    at = np.c_[places[:, 0] / size[1], 1 - places[:, 1] / size[0]]
    uv.data.foreach_set("uv", at[[i for q in quads for i in q]].ravel())
    mesh.materials.append(material)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _moved(obj, before, now, far):
    """Puts moved points of the evaluated cage back into the object's own mesh."""
    turn = np.array(obj.matrix_world)
    own = np.array([v.co for v in obj.data.vertices])
    there = own @ turn[:3, :3].T + turn[:3, 3]
    gap = np.array([((before - p) ** 2).sum(1).argmin() for p in there])
    if (np.abs(before[gap] - there) > 1e-4 * far).any():
        raise ValueError(f"{obj.name} 上还有会挪动点的修改器或形态键，先应用掉，再做眼睛")
    there += now[gap] - before[gap]
    obj.data.vertices.foreach_set(
        "co", ((there - turn[:3, 3]) @ np.linalg.inv(turn[:3, :3]).T).astype(np.float32).ravel()
    )
    obj.data.update()


def _old_eye(obj, at):
    """Is this an eyeball or lashes from before: told by where it is, since it may be reported as just a head."""
    if (kind := wires_ops.eye_part(obj)) is not None:
        return kind != "brow"
    points = walk._gathered([obj])[0].reshape(-1, 3)
    if not len(points):
        return False
    high = (points[:, 2] - at["chin"]) / (at["eye"][2] - at["chin"])
    aside = np.abs(points[:, 0]) / (at["eye"][2] - at["chin"])
    return bool(
        0.7 < np.median(high) < 1.28 and high.min() > 0.5 and high.max() < 1.5 and np.median(aside) < 1.0
    )


def _eyes(ctx, v):
    home = _folder(v["name"])
    if not (home / "walk.json").is_file():
        raise ValueError("先用 asset.cover 开工，并用 asset.walk 的 made 报上头")
    state = json.loads((home / "walk.json").read_text("utf-8"))
    folder, told = walk._pack(state["pack"])
    have = walk._tagged()[0]
    heads = [o for p in have for o in have[p] if steps.step_of(p) == "head" and walk.COVER not in o]
    heads = [o for o in heads if eyes.MADE not in o]
    made = wires_ops.cages(heads)
    at = made and wires_ops.marks(
        home, folder, told, state["height"], np.concatenate([p for p, _ in made.values()])
    )
    if not at:
        raise ValueError("还没有头，或者素材包里没有标出眼睛和嘴")
    face = wires_ops.skin(made, at)[0]
    points, quads = made[face]
    where = prefs.project_file(v["layers"])
    files = {n: where / f"{n}.png" for n in eyes.LAYERS if (where / f"{n}.png").is_file()}
    if lost := [n for n in eyes.NEEDED if n not in files]:
        raise ValueError(
            f"{v['layers']} 里缺 {'、'.join(f'{n}.png' for n in lost)}：每层一张透明图，都和整张正面图一样大"
        )
    layers = {n: photo.load(f) for n, f in files.items()}
    if flat := [n for n, a in layers.items() if a.shape[2] < 4]:
        raise ValueError(f"{'、'.join(flat)} 没有透明通道")
    now, right, left = eyes.both(points, quads, at, layers)
    folds = [len(wires.flaws(p, quads).get("MESH_FOLD", ())) for p in (points, now)]
    if kept := folds[1] > folds[0]:  # lids that were brought to the drawing before do not take it twice
        now, right, left = eyes.both(points, quads, at, layers, lids_too=False)
    _moved(bpy.data.objects[face], points, now, at["eye"][2] - at["chin"])
    for old in [o for o in ctx.scene.objects if o.get(eyes.MADE)]:
        walk._drop(old)
    size, names = layers["iris"].shape, []
    for n in right:
        image = bpy.data.images.load(str(files[n]), check_existing=True) if n in files else None
        material = _material(f"eye_{n}", image)
        for side, sheets in (("L", right), ("R", left)):
            if n not in sheets:
                continue
            obj = _sheet(f"eye_{n}_{side}", *sheets[n], size, material)
            obj[eyes.MADE] = n
            if n in TAG:
                obj[walk.PART] = f"{TAG[n]}_{side}"
            names.append(obj.name)
    found = [
        checks.found(c, q, label)
        for label, s in (("左眼", right), ("右眼", left))
        for c, q in eyes.measures(s).items()
    ]
    others = []
    for old in [
        o for o in heads if o.name != face and _old_eye(o, at)
    ]:  # kept in the file, no longer of the figure
        others.append(old.name)
        old.hide_render = old.hide_viewport = True
        del old[walk.PART]
    said = f"两只眼各 {sum(2 * len(q) for _, q, _ in right.values())} 个三角面，"
    said += "眼眶早先对好了，这次没动，只重做了眼睛" if kept else "眼眶照画上的睫毛和眼白对齐了"
    said += f"。旧的眼睛零件收起来了，不再算这个人的一部分：{'、'.join(others)}" if others else ""
    wrong = checks.judged(found)
    said += f"。{'；'.join(wrong)}" if wrong else ""
    return Result(
        True,
        said,
        {"objects": names, "head": face, "others": others, "checks": checks.row(found), "wrong": wrong},
    )


REGISTRY.add(
    Operation(
        id="asset.eyes",
        label="照图做游戏用的眼睛",
        description="Builds both eyes the way games do from transparent layers of the front drawing: a bent white, a shallow whole "
        "iris with the pupil painted on, highlight cards, a shadow strip, lashes as one band and a few spikes. Moves the lids to "
        "where the drawing has them. The head needs an opening with a closed ring of edges for each eye. Run it again after "
        "the skin has changed: it replaces its own sheets. Look at the sheets one by one, not only together.",
        params=(
            Param("name", "str", "资产名", required=True),
            Param(
                "layers",
                "str",
                "项目里的文件夹，放 eyewhite、iris、lashup，有的话再放 lashlow、highlight，都是 png",
                required=True,
            ),
        ),
        run=_eyes,
        effect="undoable",
    )
)

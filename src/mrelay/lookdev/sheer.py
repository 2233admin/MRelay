# SPDX-License-Identifier: GPL-3.0-only
"""Sheer cloth: tights, chiffon, tulle, net. Threads with gaps between them, behind any material.

Seen squarely the gaps show the skin. Seen at a slant a line of sight crosses more threads, so the edge of a
leg is darker: what gets through is (1 - cover) to the power of 1 / cos. Where cloth is pulled wide, the
threads are further apart. Models of games often have no leg in the tights: then skin is mixed in the paint.
"""

import json

import bpy
from mathutils import Vector

from ..core.ops import REGISTRY, Operation, Param, Result
from . import behind, eye_tears, light_through, material_post, toon_nodes, toon_ops

SEEN, PAINT, PULL, VERSION = "MRelay 薄纱", "MRelay 薄纱 底色", "MRelay 拉伸", 1
MARK = material_post.SHEER
PULLED = "mrelay_pulled"  # how many times wider than at rest the cloth is here; 0 where nobody has measured
WEAVE = (  # socket, value, highest
    ("盖住多少", 0.45, 1.0),
    ("边缘变浓", 1.0, 4.0),
    ("拉开变透", 2.0, 4.0),
    ("网眼", 0.0, 1.0),
    ("网眼多密", 40.0, 5000.0),
    ("线粗", 0.18, 1.0),
    ("竖纹", 0.0, 1.0),
    ("竖纹多密", 200.0, 20000.0),
    ("色带", 0.0, 1.0),
)
PRESETS = {  # weave (its mesh: holes over the length of the object), how shiny, the colour of the cloth
    "黑丝": ({"盖住多少": 0.6, "边缘变浓": 1.6}, 0.05, "#17141C"),
    "白丝": ({"盖住多少": 0.55, "边缘变浓": 0.8}, 0.05, "#F4F1F5"),
    "肉丝": ({"盖住多少": 0.35}, 0.08, "#C99A7E"),
    "薄纱": ({"盖住多少": 0.3, "边缘变浓": 0.6}, 0.02, ""),
    "网纱": ({"盖住多少": 0.12, "网眼": 1.0, "网眼多密": 260.0, "线粗": 0.2}, 0.0, ""),
    "渔网": ({"盖住多少": 0.0, "网眼": 1.0, "网眼多密": 60.0, "线粗": 0.14}, 0.0, "#17141C"),
    "赛璐璐黑丝": ({"盖住多少": 0.55, "边缘变浓": 1.2, "色带": 1.0}, 0.0, "#17141C"),
}
OF = "mrelay_sheer_of"  # the shared material this one was taken from
SHINE = "光泽"
# Mixed smoothly, not as grain; the far side of a tube is not laid over the near one.
HOW = {"surface_render_method": "BLENDED", "use_transparency_overlap": False, "use_transparent_shadow": True}


def _weave(t, i):
    """How much of the view the threads cover."""
    m, vec = t.math, t.vec
    about = t.node("ShaderNodeNewGeometry").outputs
    face = m("MAXIMUM", m("ABSOLUTE", vec("DOT_PRODUCT", about["Normal"], about["Incoming"])), 0.1)
    u, v, _ = t.node("ShaderNodeSeparateXYZ", {0: t.node("ShaderNodeTexCoord").outputs["UV"]}).outputs
    # Ribs: rows of thread that lie closer and wider in turn.
    ribs = m("SINE", m("MULTIPLY", m("MULTIPLY", u, i["竖纹多密"]), 6.283185))
    cover = m("MULTIPLY", i["盖住多少"], m("MULTIPLY_ADD", ribs, m("MULTIPLY", i["竖纹"], 0.6), 1.0))
    gaps = m("SUBTRACT", 1.0, m("MINIMUM", cover, 0.995))
    pulled = t.node("ShaderNodeAttribute", attribute_name=PULLED).outputs["Factor"]
    wide = t.node("ShaderNodeMix", {0: m("GREATER_THAN", pulled, 0.0), 2: 1.0, 3: pulled}).outputs[0]
    wide = m("POWER", m("MAXIMUM", wide, 0.05), i["拉开变透"])
    # More threads on the way at a slant, fewer where the cloth is pulled wide.
    way = m("MULTIPLY_ADD", m("SUBTRACT", m("DIVIDE", 1.0, face), 1.0), i["边缘变浓"], 1.0)
    cover = m("SUBTRACT", 1.0, m("POWER", gaps, m("DIVIDE", way, wide)))
    # Drawn by hand there are three tones: bare, half and full.
    steps = m("DIVIDE", m("FLOOR", m("MULTIPLY_ADD", cover, 3.0, 0.4)), 3.0)
    cover = t.node("ShaderNodeMix", {0: i["色带"], 2: cover, 3: m("MINIMUM", steps, 1.0)}).outputs[0]
    # A net: two sets of threads across each other, round about 0 in the middle of each.
    thread = 0.0
    for sign in ("ADD", "SUBTRACT"):
        slant = m("FRACT", m("MULTIPLY", m(sign, u, v), i["网眼多密"]))
        near = m("MULTIPLY", m("ABSOLUTE", m("SUBTRACT", slant, 0.5)), 2.0)
        thread = m("MAXIMUM", thread, m("LESS_THAN", near, m("DIVIDE", i["线粗"], m("SQRT", wide))))
    return m("MAXIMUM", cover, m("MULTIPLY", thread, i["网眼"]), clamp=True)


def _group(name, kind):
    group, new = toon_nodes._group(name, "ShaderNodeTree", VERSION)
    if not new:
        return group, None, None
    for key, value, high in WEAVE:
        toon_nodes._socket(group, key, "NodeSocketFloat", default=value, low=0.0, high=high)
    toon_nodes._socket(group, kind, f"NodeSocket{kind}", "OUTPUT")
    t = toon_nodes._Tree(group)
    return group, t, t.node("NodeGroupInput")


def seen_group():
    """Lets the view through between the threads."""
    group, t, given = _group(SEEN, "Shader")
    if t is None:
        return group
    socket = toon_nodes._socket
    socket(group, "Shader", "NodeSocketShader")
    for key, value in (("透出底下", 1.0), (SHINE, 0.05), ("影子", 0.0)):
        socket(group, key, "NodeSocketFloat", default=value, low=0.0, high=1.0)
    i, m = given.outputs, t.math
    cover = _weave(t, i)
    # Smooth yarn: a soft light along the leg, as strong as there is thread to throw it back.
    color = t.vec("SCALE", (1.0, 1.0, 1.0), m("MULTIPLY", i[SHINE], m("ADD", cover, 0.3)))
    shine = t.node("ShaderNodeBsdfAnisotropic", {"Color": color, "Roughness": 0.38}).outputs[0]
    cloth = t.node("ShaderNodeAddShader", {0: i["Shader"], 1: shine}).outputs[0]
    clear = t.node("ShaderNodeBsdfTransparent").outputs[0]
    # To a lamp it is nearly nothing: else the skin right under it would lie in its shadow.
    lamp = t.node("ShaderNodeLightPath").outputs["Is Shadow Ray"]
    cover = t.node("ShaderNodeMix", {0: lamp, 2: cover, 3: m("MULTIPLY", cover, i["影子"])}).outputs[0]
    cover = m("SUBTRACT", 1.0, m("MULTIPLY", m("SUBTRACT", 1.0, cover), i["透出底下"]))
    t.node("NodeGroupOutput", {0: t.node("ShaderNodeMixShader", {0: cover, 1: clear, 2: cloth}).outputs[0]})
    return group


def paint_group():
    """The paint of the cloth, with skin between the threads where there is no body to be seen."""
    group, t, given = _group(PAINT, "Color")
    if t is None:
        return group
    socket = toon_nodes._socket
    for key, color in (
        ("底色", (0.8, 0.8, 0.8, 1)),
        ("布的颜色", (0, 0, 0, 1)),
        ("肤色", (0.8, 0.5, 0.4, 1)),
    ):
        socket(group, key, "NodeSocketColor", default=color)
    for key in ("换颜色", "画上皮肤"):
        socket(group, key, "NodeSocketFloat", default=0.0, low=0.0, high=1.0)
    i = given.outputs
    cloth = t.mix(i["换颜色"], i["底色"], i["布的颜色"])
    bare = t.math("MULTIPLY", t.math("SUBTRACT", 1.0, _weave(t, i)), i["画上皮肤"])
    t.node("NodeGroupOutput", {0: t.mix(bare, cloth, i["肤色"])})
    return group


def pull_group():
    """Measures how much wider each face is than at rest."""
    group, new = toon_nodes._group(PULL, "GeometryNodeTree", VERSION)
    if not new:
        return group
    toon_nodes._socket(group, "Geometry", "NodeSocketGeometry")
    toon_nodes._socket(group, "Geometry", "NodeSocketGeometry", "OUTPUT")
    t = toon_nodes._Tree(group)
    given = t.node("NodeGroupInput").outputs[0]
    rest = t.node("GeometryNodeInputNamedAttribute", {"Name": "rest_position"}, data_type="FLOAT_VECTOR")
    lying = t.node("GeometryNodeSetPosition", {"Geometry": given, "Position": rest.outputs["Attribute"]})
    area = t.node("GeometryNodeInputMeshFaceArea").outputs[0]
    before = t.node(
        "GeometryNodeSampleIndex",
        {"Geometry": lying.outputs[0], "Value": area, "Index": t.node("GeometryNodeInputIndex").outputs[0]},
        domain="FACE",
    ).outputs[0]
    ratio = t.math("DIVIDE", area, t.math("MAXIMUM", before, 1e-12))
    ratio = t.math("MULTIPLY", t.math("MAXIMUM", ratio, 0.05), rest.outputs["Exists"])
    kept = t.node(
        "GeometryNodeStoreNamedAttribute", {"Geometry": given, "Name": PULLED, "Value": ratio}, domain="FACE"
    ).outputs[0]
    # From faces to corners and a little round about: cloth does not give in steps.
    named = t.node("GeometryNodeInputNamedAttribute", {"Name": PULLED}, data_type="FLOAT").outputs[
        "Attribute"
    ]
    soft = t.node("GeometryNodeBlurAttribute", {"Value": named, "Iterations": 2}).outputs[0]
    kept = t.node(
        "GeometryNodeStoreNamedAttribute", {"Geometry": kept, "Name": PULLED, "Value": soft}, domain="POINT"
    ).outputs[0]
    t.node("NodeGroupOutput", {0: kept})
    return group


def _holes(objects, mat, along):
    """Holes over one side of the picture, for so many along the object: a leg may fill a corner of the UV."""
    best = 0.0
    for obj in objects:
        mesh, uv = obj.data, obj.data.uv_layers.active
        slots = {k for k, m in enumerate(toon_ops._materials(obj)) if m == mat}
        if not uv or not mesh.vertices:
            continue
        mesh.calc_loop_triangles()
        tris = [t for t in mesh.loop_triangles if t.material_index in slots]
        flat = (
            sum(abs((b - a).cross(c - a)) for a, b, c in ([uv.uv[k].vector for k in t.loops] for t in tris))
            / 2
        )
        real = sum(t.area for t in tris)
        points = [mesh.vertices[k].co for t in tris for k in t.vertices]
        if flat < 1e-9 or not points:
            continue
        long = max(max(p[k] for p in points) - min(p[k] for p in points) for k in range(3))
        best = max(best, along * (real / flat) ** 0.5 / max(long, 1e-9))
    return min(best or along, 5000.0)


def _bends(obj):
    return bool(obj.data.shape_keys) or any(
        m.type in {"ARMATURE", "CLOTH", "LATTICE", "MESH_DEFORM", "SURFACE_DEFORM", "HOOK"}
        for m in obj.modifiers
    )


def _measure(obj, on):
    """Puts the measuring on the object, behind what bends it, or takes it off."""
    for mod in [m for m in obj.modifiers if m.type == "NODES" and m.node_group and m.node_group.name == PULL]:
        obj.modifiers.remove(mod)
    if on:
        obj.add_rest_position_attribute = True
        obj.modifiers.new(PULL, "NODES").node_group = pull_group()
    obj.update_tag()


def has_skin(ctx, obj, mats):
    """Whether a body lies under the cloth: a look inwards from some of its faces."""
    graph, world = ctx.evaluated_depsgraph_get(), obj.matrix_world
    slots = {k for k, m in enumerate(toon_ops._materials(obj)) if m in mats}
    faces = [p for p in obj.data.polygons if p.material_index in slots]
    turn, far = world.to_3x3().inverted_safe().transposed(), 0.06 * max(obj.dimensions)
    found = 0
    sample = faces[:: max(1, len(faces) // 200)]
    for face in sample:
        back = -(turn @ Vector(face.normal)).normalized()
        start = world @ face.center + back * far * 0.002
        hit, _, normal, _, other, _ = ctx.scene.ray_cast(graph, start, back, distance=far)
        found += bool(hit and other.original != obj and normal.dot(back) < 0)
    return bool(sample) and found > 0.4 * len(sample)


def _strip(mat):
    tree = mat.node_tree
    kept = json.loads(mat[MARK]) if isinstance(mat.get(MARK), str) else {}
    done = behind.strip(mat, MARK)
    for node in (
        [n for n in tree.nodes if n.type == "GROUP" and n.node_tree and n.node_tree.name == PAINT]
        if done
        else []
    ):
        source = next((k.from_socket for k in node.inputs["底色"].links), None)
        for link in list(node.outputs[0].links):
            target = link.to_socket
            tree.links.remove(link)
            if source:
                tree.links.new(source, target)
        tree.nodes.remove(node)
    if kept:
        for key, value in kept.items():
            setattr(mat, key, value)
    return done


def _lay(mat, weave, shine, color, skin):
    """skin: the colour to paint between the threads; None where a body is there to be seen."""
    with material_post.lifted(mat):
        _strip(mat)
        tree = mat.node_tree
        if color or skin:
            sockets = light_through.colors(tree)
            if not sockets:
                raise ValueError(f"材质 {mat.name} 没认出底色入口，换不了颜色也画不上皮肤")
            t = toon_nodes._Tree(tree)
            for socket in sockets:
                old = socket.links[0].from_socket if socket.is_linked else tuple(socket.default_value)
                given = {"底色": old, "换颜色": float(bool(color)), "画上皮肤": float(bool(skin))} | weave
                given |= {"布的颜色": color} if color else {}
                given |= {"肤色": skin} if skin else {}
                node = t.node("ShaderNodeGroup", given, node_tree=paint_group())
                node.label = "薄纱底色"
                node.location = socket.node.location.x - 220, socket.node.location.y
                tree.links.new(node.outputs[0], socket)
        kept = {key: getattr(mat, key) for key in HOW}
        behind.lay(mat, MARK, seen_group(), "薄纱", weave | {SHINE: shine, "透出底下": float(not skin)})
        mat[MARK] = json.dumps(kept)
        for key, value in HOW.items() if not skin else ():
            setattr(mat, key, value)


def _swap(objects, old, new):
    for obj in objects:
        for slot in obj.material_slots:
            if slot.material == old:
                slot.material = new


def _apart(objects, mat):
    """The material for these objects alone: what others wear must not turn sheer with them."""
    data = {o.data for o in objects}
    if all(o in objects or o.data in data for o in bpy.data.objects if mat in toon_ops._materials(o)):
        return mat
    own = mat.copy()
    own.name, own[OF] = f"{mat.name}·薄纱", mat
    _swap(objects, mat, own)
    return own


def _together(objects, mat):
    """Gives the objects back the material they shared."""
    if shared := mat.get(OF):
        _swap(objects, mat, shared)
        if not mat.users:
            bpy.data.materials.remove(mat)


def _run(ctx, v):
    objects = toon_ops._targets(ctx, v["objects"], ("MESH",))
    mats = behind.chosen(objects, v["materials"], toon_ops._materials)
    if v["remove"]:
        done = 0
        for mat in mats:
            with material_post.lifted(mat):
                done += _strip(mat)
            _together(objects, mat)
        for obj in objects:
            _measure(obj, False)
        return Result(True, f"{done} 个材质不再是薄纱", {"removed": done})
    if not mats:
        raise ValueError("这些物体上没有材质")
    weave, shine, color = PRESETS[v["preset"]]
    weave = {name: value for name, value, _ in WEAVE} | weave
    for key, name in (
        ("cover", "盖住多少"),
        ("edge", "边缘变浓"),
        ("stretch", "拉开变透"),
        ("mesh", "网眼多密"),
    ):
        if v[key] >= 0:
            weave[name] = v[key]
    shine = v["shine"] if v["shine"] >= 0 else shine
    color = v["color"].strip() or color
    color = eye_tears._linear(color) if color else None
    painted, along = [], weave["网眼多密"]
    mats = [_apart(objects, mat) for mat in mats]
    for mat in mats:
        own = [o for o in objects if mat in toon_ops._materials(o)]
        bare = v["under"] == "画上皮肤" or (
            v["under"] == "自动" and not any(has_skin(ctx, o, {mat}) for o in own)
        )
        if v["mesh"] < 0:
            weave = weave | {"网眼多密": _holes(own, mat, along)}
        _lay(mat, weave, shine, color, eye_tears._linear(v["skin"]) if bare else None)
        painted += [mat.name] if bare else []
    for obj in objects:
        _measure(obj, _bends(obj) and weave["拉开变透"] > 0)
    note = f"；{'、'.join(painted)} 底下没有身体，画上了肤色" if painted else ""
    return Result(
        True,
        f"{len(mats)} 个材质成了{v['preset']}{note}",
        {"materials": [m.name for m in mats], "painted": painted},
    )


def _dial(name, text, high):
    return Param(name, "float", f"{text}；-1 为跟着 preset", default=-1.0, min=-1.0, max=high)


REGISTRY.add(
    Operation(
        id="lookdev.sheer",
        label="薄纱和丝袜",
        description="正面透出皮肤，边缘变浓，拉开的地方更透；有丝袜、薄纱、网纱、渔网。接在任何材质后面，能单独去掉。"
        "游戏模型丝袜里常常没有腿，这时自动把肤色画进底色",
        params=(
            Param("objects", "str", "物体名，逗号分隔；留空为选中的", default=""),
            Param("materials", "str", "只处理这些材质，逗号分隔；留空为全部", default=""),
            Param("preset", "enum", "哪种布", default="黑丝", choices=tuple(PRESETS)),
            Param(
                "color", "str", "布的颜色 #RRGGBB；留空为跟着 preset，薄纱和网纱用材质原来的颜色", default=""
            ),
            _dial("cover", "正面看时线盖住多少", 1.0),
            _dial("edge", "斜着看变浓多少", 4.0),
            _dial("stretch", "被骨骼、表情或布料解算拉开的地方变透多少", 4.0),
            _dial("mesh", "网眼多密，贴图一边有几格；自动时按物体大小算", 5000.0),
            _dial("shine", "光泽", 1.0),
            Param(
                "under", "enum", "底下有没有身体", default="自动", choices=("自动", "透出身体", "画上皮肤")
            ),
            Param("skin", "str", "画上的肤色 #RRGGBB", default="#F0C8B4"),
            Param("remove", "bool", "去掉", default=False),
        ),
        run=_run,
    )
)

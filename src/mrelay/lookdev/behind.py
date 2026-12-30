# SPDX-License-Identifier: GPL-3.0-only
"""Nodes that go between any material and its output, and come off again in any order."""

import re

import bpy

from . import material_post, toon_nodes

COLOR = re.compile(
    r"(\w+_)?(base ?_?(color|colour|map|tex)?|albedo|diffuse( ?_?(color|map))?|main_?tex)", re.I
)
ALPHA = re.compile(r"alpha", re.I)


def _named(tree, names):
    """Inputs with such a name, the likeliest first."""
    found = [k for n in tree.nodes for k in n.inputs if names.fullmatch(k.name) and k.type != "SHADER"]
    # What a picture feeds counts for more than a plain colour, and a whole look for more than one BSDF.
    return sorted(found, key=lambda k: (k.is_linked, k.node.type == "GROUP"), reverse=True)


def _shown(tree):
    """The nodes that an output is fed by. One left lying about unconnected shows nothing."""
    feeds = {}
    for link in tree.links:
        feeds.setdefault(link.to_node.name, []).append(link.from_node)
    seen, todo = set(), [n for n in tree.nodes if n.type == "OUTPUT_MATERIAL"]
    while todo:
        node = todo.pop()
        if node.name not in seen:
            seen.add(node.name)
            todo += feeds.get(node.name, [])
    return seen


def colors(tree):
    """The inputs that take the paint: the likeliest, and its fellows on nodes of the same kind."""
    found, shown = _named(tree, COLOR), _shown(tree)
    seen = [k for k in found if k.node.name in shown]
    if not seen:  # nothing by such a name: then a plain shader's own colour, as of an emission
        plain = [n for n in tree.nodes if n.name in shown and any(o.type == "SHADER" for o in n.outputs)]
        seen = [k for n in plain for k in n.inputs if k.name == "Color" and k.type == "RGBA"]
    found = seen or found
    return [k for k in found if k.node.type == found[0].node.type and k.name == found[0].name]


def painted(tree):
    """[what the colour is fed, what the alpha is fed]; None if no input looks like one."""
    given = []
    for names in (COLOR, ALPHA):
        # A ramp has an "Alpha" too: what makes a shader comes before what only makes a value.
        found = _named(tree, names)
        looks = [k for k in found if any(out.type == "SHADER" for out in k.node.outputs)]
        socket = next(iter((names is ALPHA and looks) or found), None)
        if socket is None:
            given.append(None)
        elif socket.is_linked:
            given.append(socket.links[0].from_socket)
        else:
            value = socket.default_value
            given.append(tuple(value) if hasattr(value, "__len__") else value)
    return given


def strip(mat, mark):
    """Takes the nodes with this mark out of the line; whether there were any."""
    tree = mat.node_tree
    nodes = [n for n in tree.nodes if n.get(mark)] if tree else []
    for node in nodes:
        source = next((k.from_socket for k in node.inputs["Shader"].links), None)
        for link in list(node.outputs[0].links):
            target = link.to_socket
            tree.links.remove(link)
            if source:
                tree.links.new(source, target)
        tree.nodes.remove(node)
    if mark in mat:
        del mat[mark]
    return bool(nodes)


def lay(mat, mark, group, label, how):
    """Puts the group behind what every output of the material shows. Anything of this mark goes first."""
    with material_post.lifted(mat):
        strip(mat, mark)
        tree = mat.node_tree
        ends = [n for n in tree.nodes if n.type == "OUTPUT_MATERIAL" and n.inputs["Surface"].is_linked]
        if not ends:
            raise ValueError(f"材质 {mat.name} 的输出上没有接东西")
        t, made = toon_nodes._Tree(tree), {}
        # Where the material is cut out nothing may be laid.
        if "Alpha" in group.interface.items_tree and (alpha := painted(tree)[1]) is not None:
            how = {"Alpha": alpha} | how
        for end in ends:
            source = end.inputs["Surface"].links[0].from_socket
            key = source.node.name, source.name
            if key not in made:
                node = t.node("ShaderNodeGroup", {"Shader": source} | how, node_tree=group)
                node.label, node[mark] = label, True
                node.location = end.location.x - 200, end.location.y + 60
                made[key] = node
            tree.links.new(made[key].outputs[0], end.inputs["Surface"])
        mat[mark] = True
    return list(made.values())


def chosen(objects, materials, all_of):
    """The materials that are meant, by name; without names every one on these objects."""
    only = {n.strip() for n in materials.replace("，", ",").split(",") if n.strip()}
    mats = {m for o in objects for m in all_of(o) if m and m.node_tree}
    if missing := only - {m.name for m in mats}:
        there = "、".join(sorted(m.name for m in mats)) or "无"
        raise ValueError(f"这些物体上没有材质 {'、'.join(sorted(missing))}；现有：{there}")
    return sorted((m for m in mats if not only or m.name in only), key=lambda m: m.name)


def paint(mat, mark, group, label, how, sockets, picture="底色"):
    """Puts the group before the paint of the material; its first colour is what was there."""
    t = toon_nodes._Tree(mat.node_tree)
    for socket in sockets:
        old = socket.links[0].from_socket if socket.is_linked else tuple(socket.default_value)
        node = t.node("ShaderNodeGroup", {picture: old} | how, node_tree=group)
        node.label, node[f"{mark}_paint"] = label, True
        node.location = socket.node.location.x - 220, socket.node.location.y
        mat.node_tree.links.new(node.outputs[0], socket)


def unpaint(mat, mark, picture="底色"):
    """Takes what this mark put before the paint away."""
    tree = mat.node_tree
    for node in [n for n in tree.nodes if n.get(f"{mark}_paint")]:
        given = node.inputs[picture]
        for link in list(node.outputs[0].links):
            target = link.to_socket
            tree.links.remove(link)
            if given.is_linked:
                tree.links.new(given.links[0].from_socket, target)
        tree.nodes.remove(node)


def solid(t, alpha):
    """How much there is to lay on: nothing on the copies that let brows show through the bangs."""
    copy = t.node("ShaderNodeAttribute", attribute_name=toon_nodes.THROUGH_ATTR).outputs["Factor"]
    return t.math("MULTIPLY", alpha, t.math("LESS_THAN", copy, 0.5))


OF = "mrelay_taken_from"  # the shared material this one was taken from
LAID = (
    material_post.THROUGH,
    material_post.FILM,
    material_post.SHEER,
    material_post.WET,
    material_post.SWEAT,
    material_post.SKIN,
    material_post.FRONT,
    material_post.HOLO,
)


def swap(objects, old, new):
    for obj in objects:
        for slot in obj.material_slots:
            if slot.material == old:
                slot.material = new


def apart(objects, mat, all_of):
    """The material for these objects alone: what others wear must not change with them."""
    data = {o.data for o in objects}
    if all(o in objects or o.data in data for o in bpy.data.objects if mat in all_of(o)):
        return mat
    own = mat.copy()
    own.name, own[OF] = f"{mat.name}·单独", mat
    swap(objects, mat, own)
    return own


def together(objects, mat):
    """Gives the objects back the material they shared, once nothing is laid on theirs."""
    shared = mat.get(OF)
    if shared and not any(k in mat for k in (*LAID, material_post.SETTINGS)):
        swap(objects, mat, shared)
        if not mat.users:
            bpy.data.materials.remove(mat)


def _ink(obj):
    """(where the shell of the outline keeps its material, that material), or None without an outline."""
    mod = obj.modifiers.get(toon_nodes.OUTLINE)
    if mod is None or mod.node_group is None:
        return None
    key = next(s.identifier for s in mod.node_group.interface.items_tree if s.name == "Material")
    # The inputs are looked up anew at each use: Blender may drop what an older look pointed to.
    return (lambda mat: setattr(getattr(mod.properties.inputs, key), "value", mat)), getattr(
        mod.properties.inputs, key
    ).value


def own_ink(objects, mark):
    """The outline is a shell with a material of its own: each object gets a copy, to change with it."""
    made = []
    for obj in objects:
        found = _ink(obj)
        if not found or not found[1]:
            continue
        put, ink = found
        own = ink.copy()
        own.name, own[OF], own[f"{mark}_ink"] = f"{ink.name}·单独", ink, True
        put(own)
        obj.update_tag()
        made.append(own)
    return made


def shared_ink(objects, mark):
    for obj in objects:
        found = _ink(obj)
        if found and found[1] and f"{mark}_ink" in found[1]:
            put, own = found
            put(own[OF])
            obj.update_tag()
            if not own.users:
                bpy.data.materials.remove(own)

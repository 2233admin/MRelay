# SPDX-License-Identifier: GPL-3.0-only
"""Nodes that go between any material and its output, and come off again in any order."""

from . import material_post, toon_nodes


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

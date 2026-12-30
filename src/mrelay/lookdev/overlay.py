# SPDX-License-Identifier: GPL-3.0-only
"""Nodes laid over whatever a scene composites already, and taken off again without a trace.

There can be one of each of `ORDER`; the later ones lie over the earlier, whichever came first.
"""

from __future__ import annotations

import bpy

from . import toon_nodes

PAPER, PHOTO = ORDER = ("MRelay · 画纸", "MRelay · 动画摄影")
MADE = PAPER  # on the tree: it was made here, for there was no compositing before


def _kind(node):
    return next((name for name in ORDER if node.type == "GROUP" and node.get(name)), None)


def nodes_of(scene):
    tree = scene.compositing_node_group
    return {_kind(n): n for n in tree.nodes if _kind(n)} if tree else {}


def _was(name):
    return name + "_was"  # whether the scene was composited before


def _untouched(scene, tree, node):
    """The compositing `lay` made: the picture goes through the node to the output, and that is all."""
    others = {n.type: n for n in tree.nodes if n != node}
    if not tree.get(MADE) or len(tree.nodes) != 3 or set(others) != {"R_LAYERS", "GROUP_OUTPUT"}:
        return False
    layers = others["R_LAYERS"]
    if layers.scene != scene or layers.layer != scene.view_layers[0].name:
        return False
    if any(n.mute for n in tree.nodes) or any(link.is_muted for link in tree.links):
        return False
    made = {(layers.outputs["Image"], node.inputs[0]), (node.outputs[0], others["GROUP_OUTPUT"].inputs[0])}
    return {(link.from_socket, link.to_socket) for link in tree.links} == made


def remove(scene, name):
    """Takes one out and leaves the rest of the compositing as it was."""
    tree, there = scene.compositing_node_group, nodes_of(scene)
    node = there.pop(name, None)
    if node is None:
        return False
    inner = node.node_tree
    if _was(name) in node:
        if there:  # the last one to go puts it back
            for other, rest in there.items():
                rest[_was(other)] = bool(rest.get(_was(other), True) and node[_was(name)])
        else:
            scene.render.use_compositing = bool(node[_was(name)])
    if _untouched(scene, tree, node):  # there was no compositing before
        scene.compositing_node_group = None
        if not tree.users:
            bpy.data.node_groups.remove(tree)
    else:
        sources = [link.from_socket for link in node.inputs[0].links]  # none if it was taken out of use
        targets = [link.to_socket for link in node.outputs[0].links]
        for source in sources:
            for target in targets:
                tree.links.new(source, target)
        tree.nodes.remove(node)
        if MADE in tree and not there:  # somebody has built on it: theirs from now on
            del tree[MADE]
    if not inner.users:
        bpy.data.node_groups.remove(inner)
    return True


def lay(scene, name, inner):
    """Puts the node group last, after whatever the scene composites already."""
    remove(scene, name)
    render, tree = scene.render, scene.compositing_node_group
    if tree is None:
        tree = scene.compositing_node_group = bpy.data.node_groups.new(
            f"{name} · {scene.name}", "CompositorNodeTree"
        )
        tree[MADE] = True
        toon_nodes._socket(tree, "Image", "NodeSocketColor", "OUTPUT")
        t = toon_nodes._Tree(tree)
        layers = t.node("CompositorNodeRLayers")
        layers.scene = scene
        t.node("NodeGroupOutput", {0: layers.outputs["Image"]})
    out = next((n for n in tree.nodes if n.type == "GROUP_OUTPUT" and n.is_active_output), None)
    target = out.inputs[0] if out and out.inputs else None
    while target and target.is_linked:
        above = target.links[0].from_node
        if _kind(above) not in ORDER[ORDER.index(name) + 1 :]:
            break
        target = above.inputs[0]
    if not target or not target.is_linked:
        bpy.data.node_groups.remove(inner)
        raise ValueError("合成器节点没有接到输出，接好以后再来")
    source = target.links[0].from_socket
    node = tree.nodes.new("CompositorNodeGroup")
    node.node_tree = inner
    node[name], node[_was(name)] = True, render.use_compositing
    render.use_compositing = True
    tree.links.new(source, node.inputs[0])
    tree.links.new(node.outputs[0], target)
    return node

# SPDX-License-Identifier: GPL-3.0-only. Migrated from MRelay/scene/space_map.py (f390769).
"""Space map: a node tree with one node per scene. Origins draw asset-flow links (first socket).
The second socket is for manual planning links: they are only drawn, never read, so they trigger no task."""

import bpy
from bpy.props import PointerProperty

from ..core.ops import REGISTRY, Operation, Result
from . import logic
from .ops import origin_of

TREE = "MRelaySpaceTree"
NODE = "MRelaySpaceNode"
ASSET_INPUT = 0


class MRTree(bpy.types.NodeTree):
    bl_idname = TREE
    bl_label = "MRelay 空间地图"
    bl_icon = "SCENE_DATA"


class MRSpace(bpy.types.Node):
    bl_idname = NODE
    bl_label = "场景"
    scene_ref: PointerProperty(type=bpy.types.Scene)

    @classmethod
    def poll(cls, tree):
        return tree.bl_idname == TREE

    def init(self, context):
        self.width = 210
        for name in ("资产流向", "手动规划"):
            socket = self.inputs.new("NodeSocketFloat", name)
            socket.hide_value = True
            socket.link_limit = 4095
            self.outputs.new("NodeSocketVirtual", name)
        self.use_custom_color = True
        self.color = (0.13, 0.29, 0.33)

    def draw_buttons(self, context, layout):
        scene = self.scene_ref
        if scene is None:
            layout.label(text="场景已移除")
            return
        layout.label(text=f"{scene.name}  ·  {len(scene.objects)} 个对象")
        if scene == context.scene:
            layout.label(text="当前位置", icon="CHECKMARK")
            return
        layout.operator("mrelay.scene_switch", text="进入场景").scene = scene.name
        layout.operator("mrelay.scene_link_selected", text="链接所选物体到这里").target = scene.name


def sync_tree() -> tuple[bpy.types.NodeTree, int, int]:
    """Brings the tree in line with the scenes. Node positions survive; only asset links are rebuilt."""
    tree = next((t for t in bpy.data.node_groups if t.bl_idname == TREE and not t.library), None)
    if tree is None:
        tree = bpy.data.node_groups.new("MRelay · 空间地图", TREE)
        tree.use_fake_user = True
    nodes = {}
    for node in list(tree.nodes):
        if node.bl_idname == NODE:
            if node.scene_ref is None:
                tree.nodes.remove(node)
            else:
                nodes[node.scene_ref.name] = node
    for scene in bpy.data.scenes:
        node = nodes.get(scene.name)
        if node is None:
            node = tree.nodes.new(NODE)
            node.scene_ref = scene
            node.location = logic.map_slot(len(nodes))
            nodes[scene.name] = node
        node.label = scene.name
    for link in list(tree.links):
        if link.to_node.bl_idname == NODE and link.to_socket == link.to_node.inputs[ASSET_INPUT]:
            tree.links.remove(link)
    origins = {s.name: (origin.name if (origin := origin_of(s)) else None) for s in bpy.data.scenes}
    pairs = logic.flow_pairs(origins)
    for source, child in pairs:
        tree.links.new(nodes[source].outputs[ASSET_INPUT], nodes[child].inputs[ASSET_INPUT])
    return tree, len(nodes), len(pairs)


def _open_map(context, values):
    area = context.area
    if area is None:
        raise ValueError("请在 3D 视口中打开空间地图")
    tree, _, _ = sync_tree()
    area.type = "NODE_EDITOR"
    area.ui_type = TREE
    space = area.spaces.active
    space.pin = True
    space.node_tree = tree
    return Result(True, f"已打开 {tree.name}", {"tree": tree.name})


def _sync_map(context, values):
    _, scenes, flows = sync_tree()
    return Result(True, f"空间地图：{scenes} 个场景，{flows} 条来源连线", {"scenes": scenes, "flows": flows})


REGISTRY.add(
    Operation(
        id="scene.open_map",
        label="打开空间地图",
        description="在当前区域打开空间地图，每个场景一个节点，来源关系画为资产流向连线",
        run=_open_map,
        undo=False,
        agent=False,
    )
)
REGISTRY.add(
    Operation(
        id="scene.sync_map",
        label="刷新空间地图",
        description="按场景和来源关系更新空间地图；节点位置保留，规划连线只作标记",
        run=_sync_map,
        undo=False,
    )
)


def menu(self, context):
    if getattr(context.space_data, "tree_type", "") == TREE:
        self.layout.operator("mrelay.scene_sync_map", text="刷新空间地图")
        self.layout.operator("node.view_all", text="显示全部")


classes = (MRTree, MRSpace)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.NODE_HT_header.append(menu)


def unregister():
    bpy.types.NODE_HT_header.remove(menu)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

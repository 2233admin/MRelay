# SPDX-License-Identifier: GPL-3.0-only
import bpy
from .. import palette as p
from bpy.props import PointerProperty, StringProperty
from .space_types import SpaceCard, SpaceRelation

class MRNativeTree(bpy.types.NodeTree):
    bl_idname='MRelayNativeSpaceTree'
    bl_label='MRelay 空间地图'
    bl_icon='SCENE_DATA'

class MRNativeSpace(bpy.types.Node):
    bl_idname='MRelayNativeSpaceNode'
    bl_label='场景'
    scene_ref: PointerProperty(type=bpy.types.Scene)

    @classmethod
    def poll(cls,tree):
        return tree.bl_idname==MRNativeTree.bl_idname

    def init(self,ctx):
        self.width=210
        for name in ('资产流向','手动规划'):
            socket=self.inputs.new('NodeSocketFloat',name)
            socket.hide_value=True
            socket.link_limit=4095
            self.outputs.new('NodeSocketVirtual',name)
        self.use_custom_color=True
        self.color=p.RAISED[:3]

    def draw_buttons(self,ctx,layout):
        s=self.scene_ref
        if not s:
            layout.label(text='场景已移除')
            return
        card=SpaceCard(s.name,s.name,current=s==ctx.scene,object_count=len(s.objects))
        layout.label(text=f'{card.name}  ·  {card.object_count} 个对象')
        if card.current:
            layout.label(text='当前位置',icon='CHECKMARK')
        else:
            for act,title in [('go','进入场景'),('send','链接所选物体到这里')]:
                op=layout.operator('mrelay.map',text=title)
                op.action=act
                op.target=s.name

def sync():
    tree=next((t for t in bpy.data.node_groups if t.bl_idname==MRNativeTree.bl_idname and not t.library),None)
    if tree is None:
        tree=bpy.data.node_groups.new('MRelay · 空间地图',MRNativeTree.bl_idname)
        tree.use_fake_user=True
    nodes={}
    for n in list(tree.nodes):
        if n.bl_idname==MRNativeSpace.bl_idname:
            if not n.scene_ref:
                tree.nodes.remove(n)
            else:
                nodes[n.scene_ref.name]=n
    for scene in bpy.data.scenes:
        if scene.name not in nodes:
            n=tree.nodes.new(MRNativeSpace.bl_idname)
            n.scene_ref=scene
            i=len(nodes)
            n.location=((i%3)*310,-(i//3)*300)
            nodes[scene.name]=n
        nodes[scene.name].label=scene.name
    for link in list(tree.links):
        if link.to_node.bl_idname==MRNativeSpace.bl_idname and link.to_socket==link.to_node.inputs[0]:
            tree.links.remove(link)
    for scene in bpy.data.scenes:
        source=scene.get('mr_flow')
        if isinstance(source,bpy.types.Scene) and source.name in nodes and source!=scene:
            r=SpaceRelation(scene.name,source.name,scene.name,'asset')
            a,b=nodes[r.source_id],nodes[r.target_id]
            if not any(l.from_node==a for l in b.inputs[0].links):
                tree.links.new(a.outputs[0],b.inputs[0])
    return tree

class MR_OT_map(bpy.types.Operator):
    bl_idname='mrelay.map'
    bl_label='MRelay 空间地图'
    action: StringProperty(default='open')
    target: StringProperty()

    def execute(self,ctx):
        if self.action=='go':
            if self.target: ctx.window.scene=bpy.data.scenes[self.target]
            ctx.area.type='VIEW_3D'
        elif self.action=='send':
            ctx.window_manager.mrelay.target=bpy.data.scenes[self.target]
            bpy.ops.mrelay.action(action='link')
            sync()
        else:
            tree=sync()
            ctx.area.type='NODE_EDITOR'
            ctx.area.ui_type=MRNativeTree.bl_idname
            space=ctx.area.spaces.active
            space.pin=True
            space.node_tree=tree
        return {'FINISHED'}

def menu(self,ctx):
    if getattr(ctx.space_data,'tree_type','')==MRNativeTree.bl_idname:
        self.layout.operator('mrelay.map',text='刷新地图')
        self.layout.operator('mrelay.map',text='回到视口').action='go'
        self.layout.operator('node.view_all',text='显示全部')

classes=(MRNativeTree,MRNativeSpace,MR_OT_map)
def register():
    for c in classes: bpy.utils.register_class(c)
    bpy.types.NODE_HT_header.append(menu)
def unregister():
    bpy.types.NODE_HT_header.remove(menu)
    for c in reversed(classes): bpy.utils.unregister_class(c)

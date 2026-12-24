# SPDX-License-Identifier: GPL-3.0-only
import sys
from pathlib import Path
import bpy
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation.first_tools import TOOLS
ctx=bpy.context

def op(name,**kw):
    result=TOOLS[name](ctx,**kw)
    assert result['passed']
    return result['operation']

def empty(label,xyz,parent=None):
    obj=bpy.data.objects.new(label,None)
    ctx.collection.objects.link(obj)
    obj.parent=parent
    obj.location=xyz
    return obj

cube=ctx.object
cube.data.materials.clear()
nodes=[]
for i in range(2):
    mat=bpy.data.materials.new('Bevel')
    mat.use_nodes=True
    cube.data.materials.append(mat)
    node=mat.node_tree.nodes.new('ShaderNodeBevel')
    node.inputs['Radius'].default_value=.1*(i+1)
    nodes.append(node)
cube.data.materials.append(mat)
r=op('material_bevel_radius',target=cube.name,mode='multiply',radius=2,samples=8)
assert len(r['changes'])==2 and abs(nodes[1].inputs['Radius'].default_value-.4)<1.e-6 and nodes[0].samples==8
op('material_bevel_radius',target=cube.name,mode='add',slots=[0],radius=.1)
assert abs(nodes[0].inputs['Radius'].default_value-.3)<1.e-6
mat.node_tree.links.new(mat.node_tree.nodes.new('ShaderNodeValue').outputs[0],nodes[1].inputs['Radius'])
try:
    op('material_bevel_radius',target=cube.name,radius=.8)
except ValueError:
    pass
else:
    raise AssertionError('linked radius must not be overwritten')
assert abs(nodes[0].inputs['Radius'].default_value-.3)<1.e-6
print('MATERIAL PASS')
origin=empty('Source',(0,0,0))
destination=empty('Destination',(4,5,6))
root=empty('Tree',(1,1,1))
child=empty('Child',(2,0,0),root)
leaf=empty('Leaf',(0,3,0),child)
op('align_hierarchy',names=[child.name,root.name],source=origin.name,target=destination.name)
assert (leaf.matrix_world.translation-Vector((7,9,7))).length<1.e-5
op('align_hierarchy',names=[root.name],source=destination.name,target=origin.name,descendants=False)
assert (leaf.matrix_world.translation-Vector((7,9,7))).length<1.e-5
assert (root.matrix_world.translation-Vector((1,1,1))).length<1.e-5
print('ALIGN PASS')
cam=ctx.scene.camera
other=cam.copy()
ctx.collection.objects.link(other)
focus=bpy.data.objects[op('dynamic_focus',target=leaf.name,fstop=4.,offset=(1,0,0))['focus']]
leaf.location.y+=4
ctx.view_layer.update()
assert (focus.matrix_world.translation-leaf.matrix_world.translation-Vector((1,0,0))).length<1.e-5
assert cam.data.dof.focus_object==focus and other.data.dof.focus_object is None
print('FOCUS PASS')
cube.parent=root
constraint=cube.constraints.new('COPY_LOCATION')
constraint.target=leaf
external=cube.constraints.new('COPY_SCALE')
external.target=origin
mod=cube.modifiers.new('Mirror','MIRROR')
mod.mirror_object=child
driver=cube.driver_add('hide_render').driver
var=driver.variables.new()
var.type='TRANSFORMS'
var.targets[0].id=leaf
r=op('copy_group',target=root.name)
clones={name:bpy.data.objects[new] for name,new in r['mapping'].items()}
copy=clones[cube.name]
assert copy.parent==clones[root.name] and copy.constraints[0].target==clones[leaf.name]
assert copy.constraints[1].target==origin and copy.modifiers[0].mirror_object==clones[child.name]
assert copy.animation_data.drivers[0].driver.variables[0].targets[0].id==clones[leaf.name]
assert r['redirected']==3 and copy.data!=cube.data
assert cube.constraints[0].target==leaf
print('GROUP PASS')
tree=cube.active_material.node_tree
frame=tree.nodes.new('NodeFrame')
math=tree.nodes.new('ShaderNodeMath')
math.operation='MULTIPLY'
math.parent=frame
math.location=(22,33)
value=tree.nodes.new('ShaderNodeValue')
value.outputs[0].default_value=.42
value.parent=frame
input_node=tree.nodes.new('ShaderNodeValue')
tree.links.new(value.outputs[0],math.inputs[0])
tree.links.new(input_node.outputs[0],math.inputs[1])
group=tree.nodes.new('ShaderNodeGroup')
group.node_tree=bpy.data.node_groups.new('Test','ShaderNodeTree')
group.node_tree.interface.new_socket(name='X',in_out='INPUT',socket_type='NodeSocketFloat')
group.inputs[0].default_value=.37
tree.links.new(math.outputs[0],group.inputs[0])
r=op('copy_nodes',target=cube.name,nodes=[frame.name,group.name],offset=(123,0))
clones={name:tree.nodes[new] for name,new in r['mapping'].items()}
new=clones[math.name]
assert new.operation=='MULTIPLY' and new.parent==clones[frame.name]
assert new.inputs[0].links[0].from_node==clones[value.name] and new.inputs[1].links[0].from_node==input_node
assert abs(clones[value.name].outputs[0].default_value-.42)<1.e-6
assert clones[group.name].node_tree==group.node_tree and clones[group.name].inputs[0].links[0].from_node==new
assert r['links']==3 and r['external']==1 and (new.location-math.location).length<1.e-6
assert group.inputs[0].links[0].from_node==math
print('NODE PASS')
second=op('copy_group',target=root.name,linked=True)
linked=bpy.data.objects[second['mapping'][cube.name]]
assert linked.data==cube.data
assert linked.constraints[0].target==bpy.data.objects[second['mapping'][leaf.name]]
individual=op('copy_nodes',target=cube.name,nodes=[math.name],external_inputs=False)
node=tree.nodes[individual['mapping'][math.name]]
assert node.parent==frame and not node.inputs[0].is_linked and not node.inputs[1].is_linked
assert (node.location-math.location-Vector((300,0))).length<1.e-5
print('LINKED AND FRAME PASS')
independent=op('copy_nodes',target=cube.name,nodes=[group.name],linked=False)
assert not independent['native'] and tree.nodes[independent['mapping'][group.name]].node_tree!=group.node_tree

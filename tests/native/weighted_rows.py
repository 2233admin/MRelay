from pathlib import Path
import sys,bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import modeling_plan as mp
assert bpy.app.background
MRelay.register()
ctx=bpy.context
def run(tool,**args):
    r=mp.step(ctx,tool,**args)
    assert r['passed'],r
    return r['operation']
a=ctx.object
mat=bpy.data.materials.new('Mapping')
mat.use_nodes=True
a.active_material=mat
t=mat.node_tree
r=t.nodes.new('ShaderNodeValToRGB')
r.color_ramp.interpolation='EASE'
r.color_ramp.elements.new(.32).color=(.8,.4,.6,.2)
curves=[t.nodes.new('ShaderNode'+kind) for kind in ('RGBCurve','VectorCurve','FloatCurve')]
for n in curves:
    n.mapping.initialize()
    n.mapping.curves[0].points.new(.4,.65).handle_type='VECTOR'
    n.mapping.update()
t.links.new(r.outputs[0],curves[0].inputs['Color'])
m=run('copy_nodes',target=a.name,nodes=[n.name for n in [r]+curves])['mapping']
cr=t.nodes[m[r.name]].color_ramp
assert cr.interpolation=='EASE' and len(cr.elements)==3
assert tuple(cr.elements[1].color)==tuple(r.color_ramp.elements[1].color)
cr.elements[1].color[0]=0
assert r.color_ramp.elements[1].color[0]>.7
for n in curves:
    cm=t.nodes[m[n.name]].mapping
    assert cm.curves[0].points[1].handle_type=='VECTOR'
    for x in [.1,.3,.4,.6,.9]:
        assert abs(cm.evaluate(cm.curves[0],x)-n.mapping.evaluate(n.mapping.curves[0],x))<1e-5
assert t.nodes[m[curves[0].name]].inputs['Color'].links[0].from_node==t.nodes[m[r.name]]
b=bpy.data.objects['Camera']
c=bpy.data.objects['Light']
b['blend"val']=2.
c.location.x=1
a['drive']=0.
inputs=[dict(source=b.name,prop='blend"val',weight=2),dict(source=c.name,weight=-1)]
run('weighted_motion',target=a.name,inputs=inputs,prop='drive',start=(4,0),end=(0,8))
def value(x):
    c.location.x=x
    ctx.view_layer.update()
    return a.evaluated_get(ctx.evaluated_depsgraph_get())['drive']
vals=[value(x) for x in [1,9,-3]]; assert vals==[2,8,0],(vals,a.animation_data.drivers[0].driver.is_simple_expression)
run('weighted_motion',target=a.name,inputs=inputs,channel='location',index=2,clamp=False)
assert a.location.z==7
MRelay.unregister()
print('WEIGHTED PASS')

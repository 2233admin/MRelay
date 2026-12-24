import sys,bpy,os,traceback
from pathlib import Path
if os.getenv('MRELAY_ROWS_WINDOW')!='1':raise RuntimeError('Use an isolated window')
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
def steps():
    MRelay.register()
    win=ctx.window_manager.windows[0]
    a=next(a for a in win.screen.areas if a.type=='VIEW_3D')
    with ctx.temp_override(window=win,area=a):
        cube=ctx.object
        mat=bpy.data.materials.new('Native')
        mat.use_nodes=True
        cube.active_material=mat
        t=mat.node_tree
        g=t.nodes.new('ShaderNodeGroup')
        g.node_tree=bpy.data.node_groups.new('A','ShaderNodeTree')
        r=t.nodes.new('ShaderNodeValToRGB')
        v=t.nodes.new('ShaderNodeValue')
        t.links.new(v.outputs[0],r.inputs[0])
        r.label=g.label='same'
        a.type='NODE_EDITOR'
        a.ui_type='ShaderNodeTree'
    yield .5
    assert a.spaces.active.edit_tree==t
    for linked in (True,False):
        result=mp.step(ctx,'copy_nodes',target=cube.name,nodes=[g.name,r.name],linked=linked,external_inputs=linked)['operation']
        assert result['native']
        dest=t.nodes[result['mapping'][g.name]]
        clone=t.nodes[result['mapping'][r.name]]
        assert (dest.node_tree==g.node_tree)==linked,(linked,dest.node_tree,g.node_tree)
        assert clone.inputs[0].is_linked==linked
        assert clone.label==dest.label==g.label==r.label=='same'
        assert clone.location.x-r.location.x==300
    print('ROWS 120',flush=True)
    MRelay.unregister()
    print('WINDOW PASS',flush=True)
it=steps()
def tick():
    try:return next(it)
    except StopIteration:pass
    except Exception:traceback.print_exc()
    bpy.ops.wm.quit_blender()
    return None
bpy.app.timers.register(tick,first_interval=1)

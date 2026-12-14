import bpy,sys,tempfile
from pathlib import Path
base=Path(__file__).resolve().parent
sys.path.insert(0,str(base.parent))
def guard(ev,args):
    if ev in ('socket.connect','socket.getaddrinfo','subprocess.Popen','os.system'):
        raise RuntimeError(ev)
sys.addaudithook(guard)
import MRelay as m
m.register()
ctx=bpy.context
with tempfile.TemporaryDirectory(dir=base) as d:
    wm=ctx.window_manager
    wm.mrelay.root=d
    import json
    bpy.ops.mrelay.tool(mode='inspect')
    wm.mr_plan=json.dumps(m.assistant_tools.describe(ctx)['example'])
    bpy.ops.mrelay.tool(mode='apply')
    for mode in ('DECIMATE','SUBSURF','TRIANGULATE','SMOOTH'):
        bpy.ops.mrelay.tool(mode=mode)
    s=bpy.data.scenes.new("测试")
    wm.mrelay.target=s
    bpy.ops.mrelay.action(action='link')
    tree=m.space_map.sync()
    assert len(tree.nodes)==2 and len(tree.links)==1
    m.board.link_origin(s,None)
    assert len(m.space_map.sync().links)==0
    area=next(a for a in ctx.screen.areas if a.type=='VIEW_3D')
    with ctx.temp_override(area=area):
        bpy.ops.mrelay.map()
        assert area.type=='NODE_EDITOR' and area.spaces.active.node_tree==tree
        bpy.ops.mrelay.map(action='go',target=s.name)
        assert area.type=='VIEW_3D'
    im=bpy.data.images.new('Test',32,32,alpha=True)
    im.pixels[:]=[.2,.4,.5,1.]*1024
    for k,_,_ in m.imaging.modes:
        wm.mr_image.source=im
        wm.mr_image.mode=k
        assert bpy.ops.mrelay.image()=={'FINISHED'}
    assert len(m.relay.jobs(d))==6
    ctx.scene.mrelay_board.file=str(base/'sample.mp4')
    bpy.ops.mrelay.board(action='new')
    print('MOVIE FRAMES',ctx.scene.frame_end)
    assert ctx.scene.frame_end==24
    print('MRELAY_MAP_AND_IMAGES_PASS')
m.unregister()

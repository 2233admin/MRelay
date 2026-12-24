"""blender -b --factory-startup --python-exit-code 1 --python tests/test_interaction.py"""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import bpy
from mathutils import Vector
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay import interaction as demo
from MRelay.interaction.overlay import visible_steps, world_point
from MRelay.interaction.motion import drag_point, pointer


def action(tag):
    assert bpy.ops.mrelay.demo(action=tag)=={'FINISHED'},tag


def test_demo():
    ctx = bpy.context
    scene = ctx.scene
    cfg = scene.mr_native_demo
    cube,light = scene.objects['Cube'],scene.objects['Light']
    for role,obj in zip(demo.COLORS,[cube,scene.camera,light,cube,cube]):
        demo.cue(ctx,role,role+' · 测试',obj)
    assert len(visible_steps(cfg))==5
    assert ctx.selected_objects==[cube]
    cfg.select_on_play=True
    action('play')
    demo.advance(ctx,0.5)
    action('pause')
    previous = cfg.phase
    demo.advance(ctx,4)
    assert cfg.index==0 and cfg.phase==previous
    action('pause')
    cfg.speed='4'
    demo.advance(ctx,0.7)
    assert cfg.index==1 and ctx.selected_objects==[scene.camera]
    cfg.speed='step'
    demo.advance(ctx,3)
    assert not cfg.playing and cfg.index==1
    action('next')
    assert cfg.index==2 and ctx.selected_objects==[light]
    action('previous')
    action('stop')
    assert not cfg.show and len(cfg.steps)==5
    action('clear')
    action('record')
    assert len(cfg.steps)==1
    demo._select(ctx,cube)
    demo.record_changes(ctx)
    demo.record_changes(ctx)
    assert len(cfg.steps)==2
    action('record')
    assert not cfg.recording
    action('snapshot')
    action('remove')
    assert len(cfg.steps)==2
    step=demo.cue(ctx,'建模','锚点','Cube',point=(0,0,1))
    cube.location.x=3
    ctx.view_layer.update()
    assert (world_point(step)-Vector((3,0,1))).length<1e-5
    demo.cue(ctx,'导出','空间点',point=(1,2,3))
    assert tuple(world_point(cfg.steps[-1]))==(1,2,3)
    assert drag_point((0,0),(2,4),0.5)==(1,2)
    assert len(pointer((2,2),(20,20)))==3
    cfg.index=2
    action('focus')
    assert ctx.selected_objects==[cube]
    area=next(a for a in ctx.screen.areas if a.type=='VIEW_3D')
    region=next(r for r in area.regions if r.type=='WINDOW')
    with ctx.temp_override(area=area,region=region):
        # Background Blender has no GPU selection buffer. Exercise the scene raycast instead.
        utils=demo.view3d_utils
        origin,vector=utils.region_2d_to_origin_3d,utils.region_2d_to_vector_3d
        try:
            utils.region_2d_to_origin_3d=lambda *args:Vector((3,0,6))
            utils.region_2d_to_vector_3d=lambda *args:Vector((0,0,-1))
            obj,pt=demo.ray_hit(ctx,region,(20,30))
            assert obj==cube and abs(pt.z-1)<1e-5
        finally:
            utils.region_2d_to_origin_3d,utils.region_2d_to_vector_3d=origin,vector
    with TemporaryDirectory() as root:
        dest=str(Path(root)/'demo.blend')
        bpy.ops.wm.save_as_mainfile(filepath=dest,copy=True)
        bpy.ops.wm.open_mainfile(filepath=dest,load_ui=False)
        cfg=bpy.context.scene.mr_native_demo
        assert len(cfg.steps)==4 and cfg.steps[2].obj.name=='Cube'
        assert not cfg.playing and not cfg.recording
    print('MRELAY_INTERACTION_PASS')


if __name__=='__main__':
    MRelay.register()
    manual=not hasattr(bpy.types.Scene,'mr_native_demo')
    if manual:
        demo.register()
    try:
        test_demo()
    finally:
        if manual:
            demo.unregister()
        MRelay.unregister()

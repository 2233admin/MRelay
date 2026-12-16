# SPDX-License-Identifier: GPL-3.0-only
"""Interactive factory Blender session. Arguments after -- are a study JSON and new .blend path."""
import sys
import json
from pathlib import Path
import bpy
from mathutils import Vector

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from MRelay.automation.reference_blockout import reference_blockout

ctx=bpy.context


def arrange(win,center,height,output,report):
    areas=sorted([a for a in win.screen.areas if a.type=='VIEW_3D'],key=lambda a:a.x)
    for index,a in enumerate(areas):
        region=next(r for r in a.regions if r.type=='WINDOW')
        with ctx.temp_override(window=win,area=a,region=region):
            bpy.ops.view3d.view_axis(type='FRONT')
            space=a.spaces.active
            space.show_region_toolbar=False
            for key in ('show_floor','show_ortho_grid','show_axis_x','show_axis_y',
                        'show_axis_z','show_cursor','show_relationship_lines'):
                setattr(space.overlay,key,False)
            space.shading.color_type='MATERIAL'
            space.shading.show_cavity=True
            space.shading.cavity_type='BOTH'
            space.shading.show_specular_highlight=False
            space.region_3d.view_location=center
            space.region_3d.view_distance=height*1.58*max(1,a.width/a.height)
            if index==0:
                space.shading.show_xray=True
                space.shading.xray_alpha=.22
                space.overlay.show_wireframes=True
                space.overlay.wireframe_opacity=.23
            else:
                space.overlay.show_overlays=False
                space.region_3d.view_rotation=Vector((-.68,1,-.06)).to_track_quat('-Z','Y')
            a.tag_redraw()
    if output.exists():
        raise FileExistsError(output)
    bpy.ops.wm.save_as_mainfile(filepath=str(output))
    print('STUDY READY',report['fit'],flush=True)


def main():
    if '--factory-startup' not in sys.argv or bpy.data.filepath or bpy.app.background:
        raise RuntimeError('Use a new interactive factory process')
    source,output=map(lambda arg:Path(arg).resolve(),sys.argv[sys.argv.index('--')+1:])
    if output.suffix.lower()!='.blend' or output.exists():
        raise ValueError('Use a new .blend destination')
    data=json.loads(source.read_text('utf-8-sig'))
    for v in data['views'].values():
        path=(source.parent/v['image']).resolve(strict=True)
        if path.suffix.lower() not in {'.png','.jpeg','.jpg','.webp'}:
            raise ValueError('Reference image required')
        image=bpy.data.images.load(str(path),check_existing=True)
        image.pack()
        v['image']=image.name
    scene=ctx.scene
    scene.name='MRelay • Volume study'
    for o in list(scene.objects):
        bpy.data.objects.remove(o,do_unlink=True)
    report=reference_blockout(ctx,**data)
    bpy.data.texts.new('Projection.json').write(json.dumps(report,indent=2,ensure_ascii=False))
    front=data['views']['front']
    px=front['pixels_per_unit']
    x0,y0=front['anchor']
    w,h=bpy.data.images[front['image']].size
    guides=bpy.data.collections.new('Measurements • front')
    scene.collection.children.link(guides)
    for label,row in report['measurements']['front'].items():
        point=bpy.data.objects.new(f"{label}   {row['length']*px:.1f}px   {row['angle_deg']:.1f}°",None)
        guides.objects.link(point)
        point.location=(row['end'][0],-2,row['end'][1])
        point.empty_display_size=1/px
        point.show_name=True
        point.show_in_front=True
        point.hide_select=True
    win=ctx.window_manager.windows[0]
    def split():
        a=max((a for a in win.screen.areas if a.type=='VIEW_3D'),key=lambda a:a.width)
        with ctx.temp_override(window=win,area=a,region=next(r for r in a.regions if r.type=='WINDOW')):
            bpy.ops.screen.area_split(direction='VERTICAL',factor=.49)
        center=((w*.5-x0)/px,0,(y0-h*.5)/px)
        bpy.app.timers.register(lambda:arrange(win,center,h/px,output,report),first_interval=.3)
    bpy.app.timers.register(split,first_interval=.5)


if __name__=='__main__':
    main()

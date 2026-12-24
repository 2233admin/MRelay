# SPDX-License-Identifier: GPL-3.0-only
"""Run in an isolated factory Blender process. See mesh-workflow/references/character.md."""
import argparse
import json
from pathlib import Path
import sys
import bpy
from mathutils import Vector

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from MRelay.automation.reference_character import reference_character


def load_image(root,name):
    path=(root/name).resolve(strict=True)
    if path.suffix.lower() not in {'.png','.jpg','.jpeg','.webp'} or not path.is_file():
        raise ValueError('Use a PNG, JPEG or WebP image')
    image=bpy.data.images.load(str(path),check_existing=True)
    if not image.packed_file:
        image.pack()
    image.use_fake_user=True
    return image.name


def setup(scene):
    scene.render.engine='BLENDER_WORKBENCH'
    scene.view_settings.view_transform='Standard'
    scene.render.image_settings.file_format='PNG'
    scene.render.resolution_x=scene.render.resolution_y=900
    scene.render.resolution_percentage=100
    scene.world.color=(.87,.89,.95)
    scene.render.film_transparent=False
    sh=scene.display.shading
    sh.color_type='MATERIAL'
    sh.light='FLAT'
    sh.show_specular_highlight=False
    sh.show_cavity=True
    sh.cavity_type='WORLD'
    sh.cavity_ridge_factor=.46
    sh.cavity_valley_factor=.65
    sh.background_type='WORLD'
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type=='VIEW_3D':
                view=area.spaces.active
                view.overlay.show_overlays=False
                view.shading.color_type='MATERIAL'
                view.shading.light='FLAT'
                view.shading.show_cavity=True
                view.region_3d.view_location=(0,0,1.605)
                view.region_3d.view_distance=5.6
                view.region_3d.view_rotation=Vector((0,1,0)).to_track_quat('-Z','Y')
                view.region_3d.view_perspective='ORTHO'


def verify_export(glb,report):
    # This command runs in a dedicated factory process, after the blend was saved.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if 'FINISHED' not in bpy.ops.import_scene.gltf(disable_bone_shape=True,filepath=str(glb)):
        raise RuntimeError('GLB readback failed')
    meshes=[o for o in bpy.context.scene.objects if o.type=='MESH']
    for obj in meshes:
        obj.data.calc_loop_triangles()
    total=sum(len(o.data.loop_triangles) for o in meshes)
    if (len(meshes)!=len(report['operation']['names']) or total!=report['triangles']
            or not all(o.find_armature() and o.data.uv_layers and o.data.materials for o in meshes)
            or not any(o.data.shape_keys and 'Blink' in o.data.shape_keys.key_blocks for o in meshes)):
        raise RuntimeError('GLB lost geometry or bindings')
    return dict(triangles=total,meshes=len(meshes),blink=True)


def turnaround(scene,op,out):
    # Four references to one collection, rendered together in 3D.
    import math
    cam=scene.camera
    cam.hide_set(False)
    cam.location=(0,-12,1.60)
    cam.data.ortho_scale=11.7
    scene.render.resolution_x=1920
    scene.render.resolution_y=610
    scene.render.resolution_percentage=100
    scene.world.color=(.76,.815,.93)
    coll=bpy.data.collections[op['collection']]
    cam2=cam.copy()
    scene.collection.objects.link(cam2)
    scene.camera=cam2
    scene.collection.children.unlink(coll)
    for i,angle in enumerate((0,35,90,180)):
        empty=bpy.data.objects.new('view'+str(i),None)
        scene.collection.objects.link(empty)
        empty.instance_type='COLLECTION'
        empty.instance_collection=coll
        empty.location.x=(i-1.5)*2.83
        empty.rotation_euler.z=-math.radians(angle)
    scene.render.filepath=str(out/'Turnaround.png')
    bpy.ops.render.render(write_still=True)


def build(spec,out):
    if not bpy.app.background or bpy.data.filepath or '--factory-startup' not in sys.argv:
        raise RuntimeError('Run only in a factory background session without an open file')
    params=json.loads(spec.read_text(encoding='utf-8-sig'))
    out.mkdir(parents=True,exist_ok=False)
    ctx=bpy.context
    bpy.ops.object.select_all(action='SELECT')
    bpy.ops.object.delete(use_global=False)
    params['image']=load_image(spec.parent,params['image'])
    for view in params.get('views',{}).values():
        view['image']=load_image(spec.parent,view['image'])
    report=reference_character(ctx,**params)
    (out/'inspection.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),'utf8')
    if not report['passed']:
        raise RuntimeError('Draft rejected. Review inspection.json before exporting.')
    op=report['operation']
    scene=ctx.scene
    setup(scene)
    for name,camera in op['cameras'].items():
        scene.camera=bpy.data.objects[camera]
        scene.render.filepath=str(out/(name+'.png'))
        bpy.ops.render.render(write_still=True)
    scene.camera=bpy.data.objects[op['cameras']['Front']]
    scene.render.filepath='//preview.png'
    rig=bpy.data.objects[op['rig']]
    ctx.view_layer.objects.active=rig
    for name in op['names']+[rig.name]:
        bpy.data.objects[name].select_set(True)
    glb=out/'Character.glb'
    result=bpy.ops.export_scene.gltf(filepath=str(glb),export_format='GLB',
            use_selection=True,export_animations=False,export_skins=True,
            export_morph=True,export_cameras=False,export_lights=False)
    if 'FINISHED' not in result or not glb.is_file():
        raise RuntimeError('GLB export failed')
    bpy.ops.object.select_all(action='DESELECT')
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'Character.blend'))
    turnaround(scene,op,out)
    report['glb_readback']=verify_export(glb,report)
    (out/'inspection.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),'utf8')
    print('MODEL BUILT',report['triangles'],out)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('spec',type=Path)
    parser.add_argument('output',type=Path)
    args=parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    build(args.spec.resolve(strict=True),args.output.resolve())

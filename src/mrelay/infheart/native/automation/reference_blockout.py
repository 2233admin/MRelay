# SPDX-License-Identifier: GPL-3.0-only
"""Build editable, measured volumes. No assumptions about character class or anatomy."""
import math
import json
import bpy
from .part_geometry import build_parts
from .view_fit import compare_views


def calibrate(views):
    """Pixel outlines are measured on the original, not display-scaled clipboard previews."""
    if not isinstance(views,dict) or not views or set(views)-{'front','left','right','back'}:
        raise ValueError('Specify front, left, right or back views')
    projected={}
    measures={}
    for name,v in views.items():
        if not isinstance(v,dict) or v.get('origin') not in {'observed','inferred'}:
            raise ValueError('Label source evidence')
        image=bpy.data.images.get(v['image'])
        if not image or min(image.size)<2:
            raise ValueError('Load image '+str(v['image']))
        w,h=image.size
        def check(point):
            if (len(point)!=2 or any(type(t) not in (int,float) or not math.isfinite(t) for t in point)
                    or not 0<=point[0]<=w or not 0<=point[1]<=h):
                raise ValueError('Invalid image landmark')
            return point
        x0,y0=check(v['anchor'])
        scale=v['pixels_per_unit']
        if type(scale) not in (int,float) or not .01<=scale<=100000:
            raise ValueError('Invalid scale')
        def convert(point):
            x,y=check(point)
            return [(x-x0)/scale,(y0-y)/scale]
        if len(v['outline'])>512 or len(v.get('segments',{}))>64:
            raise ValueError('Annotation count exceeded')
        projected[name]=dict(origin=v['origin'],outline=[convert(p) for p in v['outline']])
        measures[name]={}
        for label,(a,b) in v.get('segments',{}).items():
            u,z=convert(a)
            s,t=convert(b)
            measures[name][label]=dict(start=[u,z],end=[s,t],length=math.hypot(s-u,t-z),
                                        angle_deg=math.degrees(math.atan2(t-z,s-u)))
    return projected,measures


def _reference(collection,side,view):
    image=bpy.data.images[view['image']]
    w,h=image.size
    x,y=view['anchor']
    scale=view['pixels_per_unit']
    obj=bpy.data.objects.new('Guide · '+side,None)
    collection.objects.link(obj)
    obj.empty_display_type='IMAGE'
    obj.data=image
    obj.empty_display_size=max(w,h)/scale
    obj.rotation_euler=(math.pi/2,0,{'front':0,'left':-math.pi/2,'right':math.pi/2,'back':math.pi}[side])
    u=(w*.5-x)/scale
    a,b={'front':(u,0),'left':(0,-u),'right':(0,u),'back':(-u,0)}[side]
    obj.location=(a,b,(y-h*.5)/scale)
    obj.empty_image_depth='BACK'
    obj.empty_image_side='FRONT'
    obj.show_empty_image_only_axis_aligned=True
    obj.show_empty_image_perspective=False
    obj.hide_select=True
    obj.hide_render=True
    obj['origin']=view['origin']


def reference_blockout(ctx,views,parts,palette,min_iou=.9):
    """Create a new candidate, never mutate a previous artist edit or claim final delivery."""
    if ctx.mode!='OBJECT' or type(min_iou) not in (int,float) or not 0<min_iou<=1:
        raise ValueError('Use object mode and an IoU threshold in (0,1]')
    contours,measurements=calibrate(views)
    if 'front' not in views or views['front'].get('origin')!='observed':
        raise ValueError('Start from an observed front reference')
    collection=bpy.data.collections.new('Reference volumes')
    ctx.scene.collection.children.link(collection)
    try:
        items=build_parts(collection,parts,palette)
        ctx.view_layer.update()
        fit=compare_views(ctx,items,contours)
        tasks=[]
        for name,view in fit['views'].items():
            _reference(collection,name,views[name])
            if view['iou']<min_iou and view['origin']=='observed':
                tasks.append(dict(stage='silhouette',view=name,actual=view['iou'],
                                  minimum=min_iou,location=view['worst_row']))
        record=dict(views=views,parts=parts,palette=palette,min_iou=min_iou)
        collection['design']=json.dumps(record,ensure_ascii=False,allow_nan=False)
        collection['fit']=json.dumps(fit,ensure_ascii=False,allow_nan=False)
        return dict(passed=not tasks,geometry_checked=False,fit=fit,measurements=measurements,
                    routing=dict(next='repair' if tasks else 'review_volume',tasks=tasks),
                    operation=dict(kind='reference_blockout',collection=collection.name,
                                   names=[o.name for o in items]))
    except Exception:
        for o in list(collection.objects):
            mesh=o.data if o.type=='MESH' else None
            bpy.data.objects.remove(o,do_unlink=True)
            if mesh and not mesh.users:
                materials=list(mesh.materials)
                bpy.data.meshes.remove(mesh)
                for mat in materials:
                    if mat and not mat.users:
                        bpy.data.materials.remove(mat)
        bpy.data.collections.remove(collection)
        raise

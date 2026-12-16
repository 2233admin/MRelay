# SPDX-License-Identifier: GPL-3.0-only
"""Explicit Python entry points for a local modeling planner."""
import inspect
from . import scene_actions as sc, suite, hard_surface as hs, mesh_trial, solids, geometry_gate

TOOLS = {'boolean':solids.boolean, 'normals':solids.normals, 'quad_sphere':solids.quad_sphere,
         'cleanup':hs.cleanup,'fuse':hs.fuse,'rebuild':hs.rebuild,'band_edit':hs.band_edit,
         'mirror_half':hs.mirror_half,'perimeter':hs.perimeter,'bevel':mesh_trial.bevel}


GENERATORS = {'group':sc.group,'collection':sc.collection,'align':sc.align,
              'helix':suite.spiral,'pipe':suite.tube,'capsule':suite.capsule,'ribbon':suite.band,
              'thread':suite.bolt,'patch':suite.surface,'fillet':suite.round_corner,
              'relax':suite.relax,'ink':suite.ink,'arrange':suite.arrange}
TOOLS.update(GENERATORS)
TOOLS.update(ungroup=sc.ungroup,shade=sc.shade,corner_normals=sc.normals,measure=sc.measure,fit=suite.fit,punch=suite.cut,decal=suite.project)


from . import spatial, first_tools, last_tools, trim_ops, canvases, workflows, maintenance, extra_sphere, extra_update, desktop_ops, local_tools, art_extra, workspace_ops, studio_actions, curve_ops, art_ops, extra_mesh
from .pipeline_gate import pipeline_gate
from .reference_character import reference_character
from .reference_blockout import reference_blockout
from .reference_review import reference_crop, reference_review
from .curve_fit import reference_curve_fit
from .landmark_fit import reference_landmarks
NAMED={'reference_landmarks': reference_landmarks, 'reference_crop': reference_crop,
       'reference_curve_fit': reference_curve_fit, 'reference_review': reference_review,
       'reference_blockout': reference_blockout, 'pipeline_gate': pipeline_gate,
       'reference_character': reference_character}
TOOLS.update(NAMED)
for provider in (spatial, first_tools, last_tools, trim_ops, canvases, workflows, maintenance, extra_sphere, extra_update, desktop_ops, local_tools, art_extra, workspace_ops, studio_actions, curve_ops, art_ops, extra_mesh):
    if TOOLS.keys() & provider.TOOLS.keys():
        raise RuntimeError('Duplicate operation in '+provider.__name__)
    NAMED.update(provider.TOOLS)
    TOOLS.update(provider.TOOLS)


def catalog():
    return {name:str(inspect.signature(fn)) for name,fn in TOOLS.items()}


def asset_check(ctx,objects,closed=True):
    objects=list(objects)
    report=geometry_gate.inspect(ctx,objects,closed)
    rows=[]
    graph=ctx.evaluated_depsgraph_get()
    for source in objects:
        if source.type!='MESH':
            continue
        obj=source.evaluated_get(graph)
        mesh=obj.data
        rows.append(dict(name=source.name,uv_layers=[u.name for u in mesh.uv_layers],
                         missing_material_faces=sum(p.material_index>=len(mesh.materials) or
                            mesh.materials[p.material_index] is None for p in mesh.polygons),
                         custom_normals=mesh.has_custom_normals,
                         armature=bool(source.find_armature()),
                         shape_keys=len(source.data.shape_keys.key_blocks) if source.data.shape_keys else 0))
    report['asset_observations']=rows
    return report


def step(ctx,tool,target=None,source=None,**params):
    """One step only. Re-read topology before submitting the next operation."""
    def lookup(name):
        if not isinstance(name,str) or name not in ctx.view_layer.objects:
            raise ValueError('场景中缺少对象 '+str(name))
        return ctx.view_layer.objects[name]
    if tool not in TOOLS:
        raise ValueError('未注册的建模操作')
    ctx.view_layer.update()
    if tool in NAMED:
        if target is not None:params['target']=target
        if source is not None:params['source']=source
        fn=NAMED[tool]
        inspect.signature(fn).bind(ctx,**params)
        return fn(ctx,**params)
    args=[ctx]
    if tool!='quad_sphere' and tool not in GENERATORS:
        args.append(lookup(target))
    elif target is not None:
        raise ValueError('该操作不需要目标对象')
    if tool in ('boolean','normals'):
        args.append(lookup(source))
    elif source is not None:
        raise ValueError('该操作不接收源网格')
    fn=TOOLS[tool]
    inspect.signature(fn).bind(*args,**params)
    return fn(*args,**params)

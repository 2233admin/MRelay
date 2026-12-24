# SPDX-License-Identifier: GPL-3.0-only
"""Operations on Blender materials and object dependency graphs."""
import math

import bpy
from mathutils import Vector


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _result(kind, **data):
    return dict(passed=True, issues=[], geometry_checked=False, operation=dict(kind=kind, **data))


def _object(ctx, name):
    obj = ctx.view_layer.objects.get(name)
    _check(obj is not None, f'Object not in view layer: {name}')
    return obj


def material_bevel_radius(ctx, target=None, names=(), radius=.01, mode='set', samples=None, slots=None):
    """Change each distinct material once. Shared materials intentionally affect all their users."""
    _check(mode in ('set', 'add', 'multiply') and math.isfinite(radius), 'Invalid radius adjustment')
    _check(samples is None or type(samples) is int and 2 <= samples <= 128, 'Expected 2–128 samples')
    objects = [_object(ctx, n) for n in ([target] if target else []) + list(names)]
    if not objects:
        objects = list(ctx.selected_objects)
    materials = {}
    for obj in objects:
        indices = range(len(obj.material_slots)) if slots is None else slots
        for i in indices:
            _check(type(i) is int and 0 <= i < len(obj.material_slots), 'Unknown material slot')
            mat = obj.material_slots[i].material
            if mat and mat.node_tree:
                materials[mat] = None
    edits = []
    for mat in materials:
        for node in mat.node_tree.nodes:
            if node.bl_idname != 'ShaderNodeBevel':
                continue
            socket = node.inputs['Radius']
            _check(mat.is_editable and not socket.is_linked, 'Linked or read-only bevel radius')
            old = socket.default_value
            new = {'add':old+radius, 'multiply':old*radius, 'set':radius}[mode]
            _check(0 <= new <= 100, 'Resulting radius must be within 0–100')
            edits.append((mat, node, socket, old, new, node.samples))
    _check(edits, 'No existing bevel shader in the requested slots')
    try:
        for _, node, socket, _, new, _ in edits:
            socket.default_value = new
            if samples is not None:
                node.samples = samples
    except Exception:
        for _, node, socket, old, _, old_samples in edits:
            socket.default_value = old
            node.samples = old_samples
        raise
    return _result('material_bevel_radius', changes=[dict(material=m.name, node=n.name, before=old,
                   radius=s.default_value, samples=n.samples) for m,n,s,old,_,_ in edits])


def _depth(obj):
    level = 0
    while obj.parent:
        level += 1
        obj = obj.parent
    return level


def align_hierarchy(ctx, names, source, target, descendants=True):
    """Apply one world-space change of reference, including descendants exactly once."""
    ctx.view_layer.update()
    a, b = _object(ctx, source), _object(ctx, target)
    delta = b.matrix_world @ a.matrix_world.inverted()
    items = {_object(ctx, n) for n in names}
    _check(items and ctx.mode=='OBJECT', 'Expected objects in Object mode')
    children = {c for obj in items for c in obj.children_recursive}
    affected = items | children
    _check(all(o.is_editable and o.name in ctx.view_layer.objects and not o.constraints
               and not o.animation_data and o.parent_type=='OBJECT' for o in affected),
           'Expected static, editable parent chains in the view layer')
    order = sorted(affected, key=_depth)
    bases = {o:o.matrix_basis.copy() for o in order}
    goals = {o:delta @ o.matrix_world if descendants or o in items else o.matrix_world.copy() for o in order}
    try:
        for o in order:
            if o.parent not in affected or ((descendants or o in items) != (descendants or o.parent in items)):
                o.matrix_world = goals[o]
                ctx.view_layer.update()
        for o in order:
            _check(all(math.isclose(u,v,rel_tol=2.e-5,abs_tol=2.e-5) for x,y in zip(o.matrix_world,goals[o])
                       for u,v in zip(x,y)), 'Transform cannot be represented without shear')
    except Exception:
        for obj in order:
            obj.matrix_basis = bases[obj]
        ctx.view_layer.update()
        raise
    return _result('align_hierarchy', aligned=[o.name for o in order if descendants or o in items],
                   held=[o.name for o in order if not descendants and o not in items])


def dynamic_focus(ctx, target=None, camera=None, offset=(0,0,0), fstop=2.8, bone=''):
    """Use a world-space offset and track a moving object or a pose bone."""
    cam = _object(ctx,camera) if camera else ctx.scene.camera
    obj = _object(ctx,target) if target else None
    _check(cam and cam.type=='CAMERA' and cam.is_editable and cam!=obj, 'Expected camera and distinct focus target')
    _check(not bone or obj and obj.type=='ARMATURE' and bone in obj.pose.bones, 'Unknown target bone')
    _check(len(offset)==3 and all(map(math.isfinite,offset)) and .1<=fstop<=128, 'Invalid offset or aperture')
    data = cam.data
    old = (data.dof.focus_object, data.dof.focus_subtarget, data.dof.use_dof, data.dof.aperture_fstop)
    point = bpy.data.objects.new('MRelay Focus',None)
    try:
        ctx.collection.objects.link(point)
        point.empty_display_type = 'SPHERE'
        point.empty_display_size = .12
        if obj:
            point.location = offset
            con = point.constraints.new('COPY_LOCATION')
            con.target = obj
            con.subtarget = bone
            con.use_offset = True
            con.target_space = con.owner_space = 'WORLD'
        else:
            point.location = ctx.scene.cursor.location + Vector(offset)
        if data.users>1 or not data.is_editable:
            cam.data = data.copy()
        dof = cam.data.dof
        dof.focus_object = point
        dof.focus_subtarget = ''
        dof.aperture_fstop = fstop
        dof.use_dof = True
        ctx.view_layer.update()
    except Exception:
        if cam.data != data:
            clone = cam.data
            cam.data = data
            bpy.data.cameras.remove(clone)
        else:
            data.dof.focus_object, data.dof.focus_subtarget, data.dof.use_dof, data.dof.aperture_fstop = old
        bpy.data.objects.remove(point,do_unlink=True)
        raise
    return _result('dynamic_focus', camera=cam.name, focus=point.name, target=target, fstop=dof.aperture_fstop)


def _redirect(owner, mapping):
    count = 0
    for prop in owner.bl_rna.properties:
        if prop.type!='POINTER' or prop.is_readonly:
            continue
        ref = getattr(owner,prop.identifier)
        if isinstance(ref,bpy.types.Object) and ref in mapping:
            setattr(owner,prop.identifier,mapping[ref])
            count += 1
    return count


def copy_group(ctx, target, linked=False):
    """Copy a parent tree while remapping local dependencies and preserving external targets."""
    root = _object(ctx,target)
    _check(ctx.mode=='OBJECT','Expected Object mode')
    originals = [root, *root.children_recursive]
    copies = {}
    blocks = {}
    redirected = 0
    try:
        for obj in originals:
            clone = obj.copy()
            copies[obj] = clone
            if obj.data and not linked:
                if obj.data not in blocks:
                    blocks[obj.data] = obj.data.copy()
                clone.data = blocks[obj.data]
            ctx.collection.objects.link(clone)
        for obj,clone in copies.items():
            if obj.parent in copies:
                clone.parent = copies[obj.parent]
                clone.matrix_parent_inverse = obj.matrix_parent_inverse.copy()
                clone.matrix_basis = obj.matrix_basis.copy()
            if '_mr_poses' in clone:
                del clone['_mr_poses']
            constraints = list(clone.constraints)
            if clone.pose:
                constraints.extend(c for bone in clone.pose.bones for c in bone.constraints)
            for con in constraints:
                redirected += _redirect(con,copies)
                if con.type=='ARMATURE':
                    for slot in con.targets:
                        redirected += _redirect(slot,copies)
            for mod in clone.modifiers:
                redirected += _redirect(mod,copies)
                if mod.type=='NODES':
                    for key in mod.keys():
                        ref = mod[key]
                        if isinstance(ref,bpy.types.Object) and ref in copies:
                            mod[key] = copies[ref]
                            redirected += 1
        for owner in [*copies.values(),*blocks.values()]:
            if owner.animation_data:
                for fcurve in owner.animation_data.drivers:
                    for variable in fcurve.driver.variables:
                        for t in variable.targets:
                            if t.id in copies:
                                t.id = copies[t.id]
                                redirected += 1
                            elif t.id in blocks:
                                t.id = blocks[t.id]
                                redirected += 1
        ctx.view_layer.update()
    except Exception:
        for clone in copies.values():
            bpy.data.objects.remove(clone,do_unlink=True)
        bpy.data.batch_remove(ids=[data for data in blocks.values() if not data.users])
        raise
    return _result('copy_group',root=copies[root].name, mapping={a.name:b.name for a,b in copies.items()},
                   redirected=redirected, linked=linked)


def _copy_ramp(src, dst):
    dst.color_mode = src.color_mode
    dst.interpolation = src.interpolation
    dst.hue_interpolation = src.hue_interpolation
    while len(dst.elements)>1:
        dst.elements.remove(dst.elements[-1])
    for i, stop in enumerate(src.elements):
        other = dst.elements.new(stop.position) if i else dst.elements[0]
        other.position = stop.position
        other.color = stop.color


def _copy_mapping(src, dst):
    dst.initialize()
    dst.use_clip = False
    for attr in ('extend','tone','black_level','white_level','clip_max_x','clip_max_y','clip_min_x','clip_min_y'):
        if hasattr(src, attr):
            setattr(dst, attr, getattr(src, attr))
    _check(len(src.curves)==len(dst.curves), 'Different curve counts')
    for curve, clone in zip(src.curves,dst.curves):
        pts = clone.points
        while len(pts)>2:
            pts.remove(pts[1])
        for i in (0,-1):
            pts[i].location = curve.points[i].location
            pts[i].handle_type = curve.points[i].handle_type
        for point in list(curve.points)[1:-1]:
            pts.new(*point.location).handle_type = point.handle_type
    dst.use_clip = src.use_clip
    dst.update()


def _node_context(ctx,tree):
    if bpy.app.background:
        return None
    for window in ctx.window_manager.windows:
        for area in window.screen.areas:
            if area.type!='NODE_EDITOR' or area.spaces.active.edit_tree!=tree:
                continue
            region=next((r for r in area.regions if r.type=='WINDOW'),None)
            if region:
                scope=dict(window=window,area=area,region=region)
                with ctx.temp_override(**scope):
                    if bpy.ops.node.duplicate.poll():
                        return scope


def _native_nodes(ctx,scope,tree,originals,external_inputs,offset,linked):
    groups={}
    states={n:n.select for n in tree.nodes}
    active=tree.nodes.active
    labels={n:n.label for n in originals}
    # Use short temporary identifiers so repeated labels and long node names are harmless.
    tags={str(i):n for i,n in enumerate(originals)}
    try:
        for n in states:
            n.select=n in originals
        for tag,n in tags.items():
            n.label=tag
        with ctx.temp_override(**scope):
            result=bpy.ops.node.duplicate(keep_inputs=external_inputs,linked=linked)
        _check('FINISHED' in result,'Node duplication cancelled')
        new_nodes=set(tree.nodes)-states.keys()
        copies={tags[n.label]:n for n in new_nodes}
        _check(set(copies)==originals and len(new_nodes)==len(originals),'Unexpected duplicate selection')
        for n,dst in copies.items():
            dst.label=labels[n]
            if not linked and n.type=='GROUP' and n.node_tree and dst.node_tree==n.node_tree:
                if n.node_tree not in groups:
                    groups[n.node_tree]=n.node_tree.copy()
                dst.node_tree=groups[n.node_tree]
            if n.parent not in originals:
                dst.location=n.location+Vector(offset)
        tree.nodes.active=copies.get(active,next(iter(copies.values())))
        links=[l for l in tree.links if l.to_node in new_nodes]
        return _result('copy_nodes',mapping={n.name:d.name for n,d in copies.items()},
                       links=len(links),external=sum(l.from_node not in new_nodes for l in links),
                       native=True)
    except Exception:
        for n in set(tree.nodes)-states.keys():
            tree.nodes.remove(n)
        for group in groups.values():
            if not group.users:
                bpy.data.node_groups.remove(group)
        for n,state in states.items():
            n.select=state
        tree.nodes.active=active
        raise
    finally:
        for n,label in labels.items():
            n.label=label


def copy_nodes(ctx, target, nodes, offset=(300,0), external_inputs=True, include_children=True, linked=True):
    """Duplicate material nodes, linked group definitions and frames, without taking over consumers."""
    mat = _object(ctx,target).active_material
    _check(mat and mat.is_editable and mat.node_tree and nodes and len(nodes)==len(set(nodes)), 'Select unique material nodes')
    tree = mat.node_tree
    originals = {tree.nodes[name] for name in nodes}
    if include_children:
        for n in tree.nodes:
            parent = n.parent
            while parent:
                if parent in originals:
                    originals.add(n)
                    break
                parent = parent.parent
    _check(len(offset)==2 and all(map(math.isfinite,offset)), 'Invalid node offset')
    scope=_node_context(ctx,tree)
    if scope:
        return _native_nodes(ctx,scope,tree,originals,external_inputs,offset,linked)
    groups={}
    _check(not any(n.type in ('SCRIPT','OUTPUT_MATERIAL')
                   for n in originals), 'Unsupported script or output node')
    links = [l for l in tree.links if l.to_node in originals and (external_inputs or l.from_node in originals)]
    selected = {n:n.select for n in tree.nodes}
    active = tree.nodes.active
    clones = {}
    original_locations = {n:n.location.copy() for n in originals}
    try:
        for src in sorted(originals,key=_depth):
            dst = tree.nodes.new(src.bl_idname)
            clones[src] = dst
            if src.type=='GROUP':
                if not linked and src.node_tree and src.node_tree not in groups:
                    groups[src.node_tree]=src.node_tree.copy()
                dst.node_tree = groups.get(src.node_tree,src.node_tree)
            for prop in src.bl_rna.properties:
                key = prop.identifier
                if prop.is_readonly or key in {'name','type','location','location_absolute','parent','select','node_tree','dimensions'} or key.startswith('bl_'):
                    continue
                if prop.type in ('BOOLEAN','INT','FLOAT','ENUM','STRING') or key in ('image','object','text'):
                    setattr(dst,key,getattr(src,key))
            if src.type=='VALTORGB':
                _copy_ramp(src.color_ramp,dst.color_ramp)
            if src.type in ('CURVE_RGB','CURVE_VEC','CURVE_FLOAT'):
                _copy_mapping(src.mapping,dst.mapping)
            dst.parent = clones.get(src.parent,src.parent)
            dst.location = original_locations[src] if src.parent in clones else original_locations[src]+Vector(offset)
            for before,after in [(src.inputs,dst.inputs),(src.outputs,dst.outputs)]:
                _check(len(before)==len(after),'Unsupported dynamic sockets')
                for a,b in zip(before,after):
                    _check(a.type==b.type, 'Mismatched socket types')
                    if hasattr(a,'default_value') and not b.is_property_readonly('default_value'):
                        b.default_value = a.default_value
                    b.hide = a.hide
        for link in links:
            a,b = link.from_node,link.to_node
            src = clones[a].outputs[list(a.outputs).index(link.from_socket)] if a in clones else link.from_socket
            dst = clones[b].inputs[list(b.inputs).index(link.to_socket)]
            new_link = tree.links.new(src,dst)
            new_link.is_muted = link.is_muted
        for node in tree.nodes:
            node.select = node in clones.values()
        tree.nodes.active = clones.get(active, next(iter(clones.values())))
    except Exception:
        for node in reversed(list(clones.values())):
            tree.nodes.remove(node)
        for group in groups.values():
            if not group.users:
                bpy.data.node_groups.remove(group)
        for node,state in selected.items():
            node.select = state
        tree.nodes.active = active
        raise
    return _result('copy_nodes',mapping={a.name:b.name for a,b in clones.items()},links=len(links),
                   external=sum(l.from_node not in clones for l in links),native=False)


TOOLS={fn.__name__:fn for fn in (material_bevel_radius,align_hierarchy,dynamic_focus,copy_group,copy_nodes)}

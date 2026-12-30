# SPDX-License-Identifier: GPL-3.0-only
"""Approved plans only. Yield between calls so the native timer can service Blender."""
import shutil, re, base64, datetime, json, time, uuid
import bpy
from mathutils import Matrix
from .. import mcp, modeling, relay
from ..mcp.rust import NAME


def attach(ctx, job):
    client = mcp.servers.get(NAME)
    cfg=ctx.window_manager.mr_run
    if not cfg.use_rust or (not client and not cfg.rust_launch):
        return
    if len(ctx.window_manager.windows)!=1:raise ValueError('请使用单个 Blender 窗口')
    if not client:
        if mcp.servers and mcp.base!=job['root']:raise ValueError('请重载项目配置')
        mcp.base=job['root']
        mcp.connect(NAME,True,cfg.clean_worker)
        client=mcp.servers[NAME]
        job['connecting']=True
        cfg.rust_launch=False
    elif client.status!='ready' or NAME in mcp.busy or mcp.base!=job['root']:
        raise ValueError('请检查 Rust 连接和当前项目')
    texture=cfg.rust_texture.strip()
    job.update(uv=bool(cfg.rust_uv or cfg.rust_ao or texture),ao=cfg.rust_ao,glb=cfg.rust_glb,texture=texture)
    job.update(client=client, write='--read-only' not in client.args,
               scene_id=ctx.scene.session_uid, audit=[])


def check(ctx,j):
    if (mcp.servers.get(NAME) is not j['client'] or
            ctx.scene.session_uid != j['scene_id'] or len(bpy.context.window_manager.windows)!=1):
        raise ValueError('Rust 连接或场景变化，请使用单个 Blender 窗口')


def call(j,tool,**args):
    check(bpy.context,j)
    j['inflight']=(tool,args.get('action'))
    mcp.invoke(NAME,tool,args,internal=True)
    while NAME in mcp.busy:
        yield
    check(bpy.context,j)
    j.pop('inflight',None)
    r=mcp.responses.get(NAME)
    if not r or r.is_error:
        raise ValueError(mcp.results.get(NAME,'Rust 未返回结果'))
    if tool=='render' and args.get('action')=='status' and r.data.get('state')=='running':
        j['render_entry']['progress']=r.data.get('progress',{})
        j['render_entry']['elapsed_s']=r.data.get('elapsed_s',0)
        for area in j['window'].screen.areas:
            if area.type=='VIEW_3D':area.tag_redraw()
        ledger(j,'running')
        return r
    j['audit'].append(dict(tool=tool,action=args.get('action',args.get('view','')),
                           text=r.text,data=r.data))
    (j['folder']/'rust.json').write_text(json.dumps(j['audit'],ensure_ascii=False,indent=2),encoding='utf8')
    return r


def compile_parts(ctx,parts):
    prefix='MR_'+uuid.uuid4().hex[:10]
    names,steps,colors=[],[],{}
    for i,p in enumerate(parts):
        modeling._validate(p)
        name=f'{prefix}_{i}'
        names.append(name)
        colors.setdefault(tuple(p['color']),[]).append(name)
        shape=p['shape']
        options={'box':{'size':1},'sphere':{'radius':.5,'segments':32,'ring_count':16},
                 'cone':{'radius1':.5,'radius2':0,'depth':1},
                 'cylinder':{'radius':.5,'depth':1},
                 'torus':{'major_radius':.375,'minor_radius':.125,'major_segments':40,'minor_segments':16}}[shape]
        pos=[a+b for a,b in zip(ctx.scene.cursor.location,p['position'])]
        scale=list(p['size'])
        # Blender torus uses the tube diameter for Z. MRelay size is full extent.
        if shape=='torus':scale[2]*=4
        steps.append(dict(op='object',args=dict(action='create',kind='cube' if shape=='box' else shape,
                          name=name,location=pos,rotation=p['rotation'],scale=scale,options=options)))
    for i,(color,targets) in enumerate(colors.items()):
        steps.append(dict(op='material',args=dict(name=f'{prefix}_RGB{i}',objects=targets,base_color=color)))
    return names,steps


def build(ctx,j):
    parts=j['plan']['model']['parts']
    # Repeated meshes are cheaper to clone locally than to recreate via bpy operators.
    distinct={(p['shape'],tuple(p['size'])) for p in parts}
    if len(parts)>=8 and len(distinct)*2<=len(parts):
        j['fallback']='复用几何模板，独立网格'
        j['objects']=modeling.generate(ctx,parts)
        yield from finish_parts(j)
        return
    names,steps=compile_parts(ctx,parts)
    if len(steps)>200 or ctx.space_data.local_view or ctx.scene.library:
        j['fallback']='超出单批限制或局部视图，使用原生建模'
        j['objects']=modeling.generate(ctx,parts)
        yield from finish_parts(j)
        return
    cursor=tuple(ctx.scene.cursor.location)
    dry=yield from call(j,'batch',steps=steps,dry_run=True,atomic=True)
    if cursor!=tuple(ctx.scene.cursor.location) or any(bpy.data.objects.get(n) for n in names):
        raise ValueError('游标或对象名称已变化，请重新制作')
    yield from call(j,'batch',steps=steps,atomic=True,expected_revision=dry.data.get('revision_before'))
    objects=[ctx.scene.objects[n] for n in names]
    for old in list(ctx.selected_objects):
        old.select_set(False)
    for ob,p in zip(objects,parts):
        ob.data.transform(Matrix.Diagonal((*ob.scale,1)))
        ob.scale=(1,1,1)
        if p['shape'] in ('sphere','torus','cylinder'):
            for face in ob.data.polygons:
                face.use_smooth=len(face.vertices)==4
        ob.active_material.diffuse_color=(*p['color'],1)
        ob.select_set(True)
    ctx.view_layer.objects.active=objects[0]
    j['objects']=objects
    yield from finish_parts(j)


def finish_parts(j):
    objects=j['objects']
    if j['uv']:
        yield from call(j,'uv',objects=[o.name for o in objects],method='smart')
    if j['texture']:
        yield from call(j,'assets',action='import',source='polyhaven',kind='texture',
                        id=j['texture'],resolution='2k',object=objects[0].name)
    if j['ao']:
        for i,ob in enumerate(objects):
            path=j['folder']/f'ao-{i:03}.png'
            yield from call(j,'bake',object=ob.name,kind='ao',size=512,samples=4,
                            output=str(path),connect=False,preview_size=0)
            if not path.is_file():raise ValueError('AO 输出缺失')
            j['files'].append(str(path))
    for old in list(bpy.context.selected_objects):old.select_set(False)
    for ob in objects:ob.select_set(True)
    bpy.context.view_layer.objects.active=objects[0]


def image_file(j,r):
    if not r.images:
        raise ValueError('未收到四视图')
    img=r.images[0]
    path=j['folder']/('angles'+{'image/jpeg':'.jpg','image/png':'.png','image/webp':'.webp'}[img.mime_type])
    path.write_bytes(base64.b64decode(img.data,validate=True))
    j['files'].append(str(path))
    return path


def inspect_pixels(j,path):
    r=yield from call(j,'look',view='image',targets=[str(path)],stats=True)
    stats=r.data['stats'][0]
    if not stats['pixels'] or stats['near_black_pct']>=99.9 or stats['clipped_pct']>=99.9:
        raise ValueError('画面全黑、严重过曝或透明，请检查 '+path.name)
    verdict={'balanced':'曝光均衡','dark':'偏暗','very dark':'过暗','overexposed':'过曝'}.get(stats['verdict'],stats['verdict'])
    j['visual']=f"亮度 {stats['mean_luminance']:.2f} · {verdict}"


def overlap_groups(names):
    """Bridge limit 120. Each pair, including cross-block pairs, occurs in a request."""
    if len(names)<=120:
        if len(names)>1:yield names
        return
    from itertools import combinations
    blocks=[names[i:i+60] for i in range(0,len(names),60)]
    for first,second in combinations(blocks,2):
        yield first+second


MESH_ERRORS={'no faces':'没有面','non-manifold':'三个以上的面共用一条边',
             'opposite ways':'相邻的面朝向相反','inside-out':'里外翻了'}
_MESH_ROW=re.compile(r'\s*(.*): \d+v \d+e \d+f \d+t \| ')
_MESH_TOTAL=re.compile(r'\s*\d+ object\(s\), ([0-9,]+) triangles in total: (\d+) error\(s\), (\d+) warning')


def mesh_report(text):
    """What `measure check` found: its last line, triangles, errors, warnings and [(object, error)]. None without one."""
    name,found='',[]
    for line in text.splitlines():
        if row:=_MESH_ROW.match(line):
            name=row[1]
        elif name and line.lstrip().startswith('ERROR '):
            found.append((name,line.strip()[6:]))
        elif total:=_MESH_TOTAL.match(line):
            return line.strip(),total[1],int(total[2]),int(total[3]),found
    return None


def stop_on_errors(j,text):
    """Keep what the mesh check found with the job. A mesh with errors ends the run before anything is handed over."""
    report=mesh_report(text)
    if not report:
        raise ValueError('网格检查没有给出结果 · 详见 rust.json')
    j['mesh_summary'],tri,errors,warnings,found=report
    j['mesh_label']=f'{tri} 三角面 · {errors} 错误 · {warnings} 警告'
    j['mesh_errors']=errors
    if errors:
        name,first=found[0] if found else ('','')
        first=next((said for key,said in MESH_ERRORS.items() if key in first),first)
        raise ValueError(f'网格有 {errors} 处错误 · {first} · {name} · 详见 rust.json')


def review(ctx,j):
    names=[o.name for o in j['objects']]
    meshes=[o.name for o in j['objects'] if o.type=='MESH']
    if any(any(c in n for c in '*?[]') for n in names):
        raise ValueError('目标名含通配符，请改名后复核')
    steps=[dict(op='measure',args=dict(action='bounds',objects=names))]
    if meshes:
        steps.append(dict(op='measure',args=dict(action='check',objects=meshes)))
        for group in overlap_groups(meshes):
            steps.append(dict(op='measure',args=dict(action='overlaps',objects=group)))
    if j.get('camera'):
        camera=j['camera']
        target=camera.parent if j['plan']['camera']['motion']=='orbit' else camera
        if target and target.animation_data:
            steps.append(dict(op='animate',args=dict(action='get',target='object:'+target.name)))
    if meshes and j['plan']['model']['source']=='create' and j['write']:
        mat=j['objects'][0].active_material
        if mat and mat.use_nodes:
            steps.append(dict(op='nodes',args=dict(action='get',target='material:'+mat.name)))
    report=yield from call(j,'batch',steps=steps)
    if meshes:
        stop_on_errors(j,report.text)
    r=yield from call(j,'look',view='angles',targets=names,isolate=True)
    path=image_file(j,r)
    yield from inspect_pixels(j,path)
    j['files'].append(str(j['folder']/'rust.json'))
    if j['write']:
        publish(j,path,'四视图')
    if j['write'] and j['glb'] and j['plan']['model']['source']=='create':
        from .geometry_gate import enforce
        enforce(ctx,j)
        out=j['folder']/'model.glb'
        yield from call(j,'file',action='export',objects=names,path=str(out))
        if not out.is_file() or out.stat().st_size<12:raise ValueError('GLB 导出失败')
        j['files'].append(str(out))
        publish(j,out,'模型 · GLB')


def publish(j,path,title):
    # Keep the delivery intact. The browser only trusts regular files in each job directory.
    item=relay.submit(j['root'],'asset',prompt=title,source=path)
    from ..workbench import assets
    assets.invalidate()
    return item


def ledger(j,status,error=''):
    entry=j['render_entry']
    entry.update(status=status,error=error)
    previous=j.get('last_render_state')
    relay.save(relay.location(j['root'],entry['id']),entry)
    if previous!=status:
        from ..workbench import assets
        assets.invalidate()
        j['last_render_state']=status


def render(ctx,j):
    scene=ctx.scene
    path=j['folder']/'preview.png'
    w,h=scene.render.resolution_x,scene.render.resolution_y
    ratio=min(1280/max(w,h),scene.render.resolution_percentage/100)
    params=dict(action='start',resolution=[max(4,int(x*ratio)) for x in (w,h)],output=str(path))
    if scene.render.engine=='CYCLES':
        params['samples']=min(16,scene.cycles.samples)
    r=yield from call(j,'render',**params)
    ident=uuid.uuid4().hex[:16]
    j['render_entry']=dict(id=ident,kind='rust_render',created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                           remote_id=r.data['job_id'],name='相机预览',source='',result='',prompt='',sha256='')
    relay.location(j['root'],ident).mkdir()
    ledger(j,'running')
    deadline=time.monotonic()+1800
    while True:
        if time.monotonic()>deadline:raise TimeoutError('后台预览超过 30 分钟')
        until=time.monotonic()+.45
        while time.monotonic()<until:
            yield
        r=yield from call(j,'render',action='status',job_id=j['render_entry']['remote_id'])
        if r.data['state']!='running':
            break
    if r.data['state']!='succeeded' or not path.is_file() or not path.stat().st_size:
        raise ValueError(r.data.get('error') or '后台渲染未完成')
    entry=j['render_entry']
    result=relay.location(j['root'],entry['id'])/'preview.png'
    shutil.copyfile(path,result)
    entry.update(result=str(result),sha256=relay.digest(result),progress=r.data.get('progress',{}),
                 elapsed_s=r.data.get('elapsed_s',0))
    ledger(j,'done')
    scene.mrelay_shots.last_preview=str(path)
    j['files'].append(str(path))
    while j['paused'] or j['awaiting']:
        yield
    yield from inspect_pixels(j,path)


def advance(ctx,j,role):
    if 'client' not in j:
        return True
    if 'pending' not in j:
        if role=='建模' and j['write'] and j['plan']['model']['source']=='create':
            fn=build
        elif role=='复核':
            fn=review
        elif role=='预览' and j['write']:
            fn=render
        else:
            return True
        j['pending']=fn(ctx,j)
    try:
        next(j['pending'])
        ctx.window_manager.mr_run.status='Rust · '+role+'处理中'
        return False
    except StopIteration:
        del j['pending']
        return True


def cancel(j,reason):
    if 'pending' not in j:
        return
    j['pending'].close()
    entry=j.get('render_entry')
    if entry and entry['status']=='running':
        ledger(j,'cancelled' if '已停止' in reason else 'failed',reason)
    if (entry or j.get('inflight')==('render','start')) and mcp.servers.get(NAME) is j['client']:
        def send():
            if mcp.servers.get(NAME) is not j['client']:
                return
            if NAME in mcp.busy:
                return .1
            result=mcp.responses.get(NAME)
            ident=entry['remote_id'] if entry else (result.data.get('job_id') if result else None)
            if ident and (not entry or not entry['result']):
                mcp.invoke(NAME,'render',dict(action='cancel',job_id=ident),internal=True)
        bpy.app.timers.register(send,first_interval=.05)

"""MRelay local service client. Never follows redirects, uses proxies or calls the cloud."""
from pathlib import Path
import os
import http.client,json,sys,uuid,time,urllib.parse,shutil,struct

def req(port,path,body=None,ctype='application/json',binary=False):
    conn=http.client.HTTPConnection('127.0.0.1',port,timeout=150)
    try:
        if isinstance(body,dict): body=json.dumps(body).encode()
        conn.request('GET' if body is None else 'POST',path,body,{'Content-Type':ctype})
        r=conn.getresponse()
        if r.status!=200: raise RuntimeError(f'本机 {port} HTTP {r.status} '+r.read(512).decode(errors='replace'))
        if binary: return r.read(256*1024**2)
        return json.loads(r.read(4*1024**2))
    finally: conn.close()

def resolve_checkpoint(choice=''):
    info=req(8192,'/object_info/ImageOnlyCheckpointLoader')
    available=info['ImageOnlyCheckpointLoader']['input']['required']['ckpt_name'][0]
    if isinstance(available,str):
        available=info['ImageOnlyCheckpointLoader']['input']['required']['ckpt_name'][1]['options']
    if choice:
        if choice not in available: raise ValueError('找不到权重，请核对模型设置')
        return choice
    matches=[v for v in available if 'hunyuan' in v.lower() and '3d' in v.lower()]
    if len(matches)==1:return matches[0]
    if len(available)==1:return available[0]
    raise ValueError('请在插件偏好设置中填写与工作流兼容的权重名')

def workflow(image,seed,steps,res,checkpoint):
    def n(name,**kw): return dict(class_type=name,inputs=kw)
    return {
        '1':n('ImageOnlyCheckpointLoader',ckpt_name=checkpoint),
        '2':n('LoadImage',image=image),
        '3':n('ModelSamplingAuraFlow',model=['1',0],shift=1.0),
        '4':n('EmptyLatentHunyuan3Dv2',resolution=4096,batch_size=1),
        '5':n('CLIPVisionEncode',clip_vision=['1',1],image=['2',0],crop='center'),
        '6':n('Hunyuan3Dv2Conditioning',clip_vision_output=['5',0]),
        '7':n('KSampler',model=['3',0],positive=['6',0],negative=['6',1],latent_image=['4',0],seed=seed,steps=steps,cfg=5.0,sampler_name='euler',scheduler='normal',denoise=1.0),
        '8':n('VAEDecodeHunyuan3D',samples=['7',0],vae=['1',2],num_chunks=8000,octree_resolution=res),
        '9':n('VoxelToMesh',voxel=['8',0],algorithm='surface net',threshold=.6),
        '10':n('SaveGLB',mesh=['9',0],filename_prefix='MRelay/model')}

def custom_graph(graph,image,seed,steps,res):
    nodes=graph.get('prompt',graph)
    if not isinstance(nodes,dict) or not nodes or len(nodes)>300:raise ValueError('请选择 API 格式的工作流')
    load=[];save=[]
    for key,node in nodes.items():
        kind=node['class_type']
        args=node['inputs']
        if kind=='LoadImage':load.append(key)
        if kind=='SaveGLB':save.append(key)
        for name,value in list(args.items()):
            if isinstance(value,str) and value in ('$SEED','$STEPS','$RESOLUTION'):
                args[name]={'$SEED':seed,'$STEPS':steps,'$RESOLUTION':res}[value]
    if len(load)!=1 or len(save)!=1:raise ValueError('工作流需要一个 LoadImage 和一个 SaveGLB')
    nodes[load[0]]['inputs']['image']=image
    nodes[save[0]]['inputs']['filename_prefix']='MRelay/model'
    return nodes,save[0]

def generate(folder,source,seed=42,steps=20,res=192,progress=print,checkpoint='',graph=None):
    if graph is None:checkpoint=resolve_checkpoint(checkpoint)
    if source.suffix.lower() not in ('.png','.jpeg','.jpg','.webp') or source.stat().st_size>32*1024**2:
        raise ValueError('请选择 32 MB 以内的 PNG、JPEG 或 WebP')
    name=uuid.uuid4().hex+source.suffix.lower()
    b=uuid.uuid4().hex
    data=(f'--{b}\r\nContent-Disposition: form-data; name="image"; filename="{name}"\r\nContent-Type: application/octet-stream\r\n\r\n'.encode()+source.read_bytes()+f'\r\n--{b}--\r\n'.encode())
    image=req(8192,'/upload/image',data,'multipart/form-data; boundary='+b)['name']
    nodes,out=custom_graph(graph,image,seed,steps,res) if graph is not None else (workflow(image,seed,steps,res,checkpoint),'10')
    result=req(8192,'/prompt',{'prompt':nodes})
    key=result['prompt_id']
    progress('正在生成模型')
    for i in range(1800):
        time.sleep(1)
        h=req(8192,'/history/'+key).get(key)
        if not h: continue
        if h.get('status',{}).get('status_str')=='error':
            errors=[x for t,x in h['status']['messages'] if t=='execution_error']
            raise RuntimeError(str(errors[-1].get('exception_message','推理失败') if errors else '任务中断')[:350])
        entries=h['outputs'][out]
        files=[f for items in entries.values() if isinstance(items,list) for f in items if isinstance(f,dict) and f.get('filename','').lower().endswith('.glb')]
        if not files: raise ValueError('未找到 GLB 输出 '+str(entries)[:300])
        f=files[0]
        query=urllib.parse.urlencode(dict(filename=f['filename'],subfolder=f.get('subfolder',''),type='output'))
        blob=req(8192,'/view?'+query,binary=True)
        if blob[:8]!=b'glTF\x02\x00\x00\x00' or len(blob)!=struct.unpack_from('<I',blob,8)[0]: raise ValueError('模型下载不完整')
        path=folder/'model.glb'
        path.write_bytes(blob)
        return dict(result=str(path),local_id=key,checkpoint=checkpoint)
    raise TimeoutError('本地任务仍可能运行，请查看 ComfyUI 历史')
    
def read_state(path):
    # During a Win32 replace, a new open may see a transient sharing violation.
    for attempt in range(4):
        try:
            return json.loads(path.read_text(encoding='utf8'))
        except PermissionError as exc:
            if os.name!='nt' or attempt==3:
                raise
            time.sleep(.003*(attempt+1))


def save_state(path,value,*,timeout=2.0):
    """Keep the last complete JSON visible while Windows readers hold the old file."""
    tmp=path.with_name('.'+path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        tmp.write_text(json.dumps(value,ensure_ascii=False),encoding='utf8')
        deadline=time.monotonic()+timeout
        delay=.005
        while True:
            try:
                os.replace(tmp,path)
                return
            except PermissionError as exc:
                # A standard open() on Windows does not share DELETE access.
                if getattr(exc,'winerror',None) not in (5,32,33) or time.monotonic()>=deadline:
                    raise
                time.sleep(delay)
                delay=min(.08,delay*2)
    finally:
        tmp.unlink(missing_ok=True)


if __name__=='__main__':
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    folder=Path(sys.argv[1]).resolve()
    def write(**value):
        save_state(folder/'state.json',value)
    def progress(message): write(status='running',message=message)
    try:
        args=read_state(folder/'request.json')
        if args['mode']=='plan':
            import crew
            opts={k:args[k] for k in ('team','demo','speed','skill','guidance','recipient','observation') if k in args}
            result={'plan':crew.plan(args['brief'],progress,args.get('previous'),args.get('revision',''),args.get('selection',[]),**opts)}
        elif args['mode']=='mesh':
            result=generate(folder,Path(args['source']),args['seed'],args['steps'],args['resolution'],progress,args.get('checkpoint',''),args.get('graph'))
        else: raise ValueError('unknown request')
        write(status='done',**result)
    except Exception as e:
        write(status='failed',message=str(e)[:400])
        raise

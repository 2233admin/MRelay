"""Project ledger. No background service, network access or host imports at import time."""
from pathlib import Path
import datetime, hashlib, json, os, re, shutil, uuid

DEFAULT = Path.home() / 'MRelayProjects' / 'default'
IMAGES = {'.jpg','.jpeg','.png','.webp'}
MEDIA = IMAGES | {'.obj','.glb','.fbx','.mp4','.mov','.webm','.exr','.wav','.blend','.usd','.usdz','.stl'}
CLOUD = ('text3d','image3d')

def project(root):
    p = Path(root).expanduser().resolve()
    for sub in ('inbox','jobs'):
        (p/sub).mkdir(parents=True,exist_ok=True)
    return p

def location(root, ident):
    if not re.fullmatch('[a-f0-9]{16}',ident):
        raise ValueError('无效任务编号')
    return project(root)/'jobs'/ident

def save(folder, item):
    tmp = folder / (uuid.uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(item,ensure_ascii=False,indent=2),encoding='utf8')
    os.replace(tmp,folder/'job.json')
    return item

def get(root,ident):
    return json.loads((location(root,ident)/'job.json').read_text(encoding='utf8'))

def jobs(root):
    return sorted((get(root,f.parent.name) for f in (project(root)/'jobs').glob('*/job.json')),
                  key=lambda j:j['created'],reverse=True)

def digest(path):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def submit(root,kind,prompt='',source=''):
    if kind not in CLOUD+('asset',):
        raise ValueError(kind)
    if kind in ('text3d',):
        if not prompt.strip() or source:
            raise ValueError('请填写提示词，不附文件')
    else:
        path=Path(source).resolve()
        if not path.is_file() or path.suffix.lower() not in (IMAGES if kind=='image3d' else MEDIA):
            raise ValueError('素材文件不存在或格式不支持')
    ident=uuid.uuid4().hex[:16]
    folder=location(root,ident)
    folder.mkdir()
    j=dict(id=ident,created=datetime.datetime.now(datetime.timezone.utc).isoformat(),
           kind=kind,status='queued',prompt=prompt,source='',result='',error='',remote_id='',name='',sha256='')
    if source:
        target=folder/('input'+path.suffix.lower())
        shutil.copyfile(path,target)
        j.update(source=str(target),name=path.name,sha256=digest(target))
    if kind=='asset':
        j.update(status='done',result=j['source'])
    return save(folder,j)

def ingest(root):
    seen={(j['name'],j['sha256']) for j in jobs(root) if j['kind']=='asset'}
    added=[]
    for f in (project(root)/'inbox').iterdir():
        if f.is_file() and not f.is_symlink() and f.suffix.lower() in MEDIA and '.partial.' not in f.name:
            if (f.name,digest(f)) not in seen:
                added.append(submit(root,'asset',source=f))
    return added


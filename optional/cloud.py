from pathlib import Path
import os, sqlite3
from MRelay.relay import location, get, save, digest, CLOUD

def run(root,ident,approve=False):
    folder=location(root,ident)
    lock=sqlite3.connect(folder/'lock.sqlite',timeout=0)
    try:
        lock.execute('BEGIN EXCLUSIVE')
        j=get(root,ident)
        kind=j['kind']
        if j['status']=='done':
            return j
        if j['kind']=='image3d' and not j['source']:
            raise ValueError('缺少输入文件')
        if j['source'] and (Path(j['source']).resolve().parent!=folder or digest(j['source'])!=j['sha256']):
            raise ValueError('输入文件已变更，请重新入队')
        if kind in CLOUD:
            if not approve:
                raise PermissionError('联网需要逐单授权')
            from . import tripo
            if not os.getenv('TRIPO_API_KEY'):
                raise ValueError('请先设置本次会话的 TRIPO_API_KEY')
            region=os.getenv('TRIPO_REGION','') or 'global'
            if j['status']=='queued':
                j.update(status='submitting',region=region)
                save(folder,j)
                try:
                    j['remote_id']=tripo.create(kind,j['prompt'],j['source'])
                except Exception as exc:
                    save(folder,dict(j,status='uncertain',error=str(exc)))
                    raise
                j.update(status='remote')
                save(folder,j)
            if j['status']!='remote' or region!=j['region']:
                raise ValueError('禁止重复提交，请核对账号区域和服务商记录')
            dst=folder/'model.glb'
            try:
                if not tripo.poll(j['remote_id'],dst):
                    return j
            except tripo.TaskFailed as exc:
                save(folder,dict(j,status='failed',error=str(exc)))
                raise
        else:
            raise ValueError(kind)
        return save(folder,dict(j,status='done',result=str(dst),error=''))
    finally:
        lock.close()



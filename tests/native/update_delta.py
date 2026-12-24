import sys,tempfile,zipfile,hashlib,stat,bpy
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import extra_update as m
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    def create(name,version,entry=None,bad=False):
        file=root/(name+str(version)+'.zip')
        with zipfile.ZipFile(file,'w') as z:
            code='bl_info = '+repr({'name':name,'version':(1,version,0),'blender':(4,2,0)})+'\nraise RuntimeError("never imported")'
            if bad:
                code="bl_info = dict()"
            z.writestr(name+'/__init__.py',code)
            z.writestr(name+'/lib/node.py','')
            if entry:
                z.writestr(entry,'bad')
        return file.name,hashlib.sha256(file.read_bytes()).hexdigest()
    def call(op,**kw):
        return m.TOOLS['addon_'+op](bpy.context,library=tmp,**kw)['operation']
    def reject(op,**kw):
        try:call(op,**kw)
        except (ValueError,OSError,FileNotFoundError):return
        raise AssertionError('Should reject')
    for addon in ('MRelay','MESHmachine','MACHIN3tools'):
        one,h1=create(addon,1)
        two,h2=create(addon,2)
        reject('use',archive=one,sha256=h2)
        a=call('use',archive=one,sha256=h1)
        assert (Path(a['folder'])/'lib/node.py').exists()
        original=Path.rename
        def fail(src,dest):
            if src.name=='slot':
                raise OSError('simulated failure')
            return original(src,dest)
        with patch.object(Path,'rename',fail):
            reject('use',archive=two,sha256=h2)
        assert call('rescan')['active'][addon]['sha256']==h1
        b=call('use',archive=two,sha256=h2)
        reject('rollback',addon=addon,backup=b['backup'],sha256=h2)
        assert call('rollback',addon=addon,backup=b['backup'],sha256=h1)['version']==[1,1,0]
        reject('remove',addon=addon,sha256=h2)
        removed=call('remove',addon=addon,sha256=h1)
        assert addon not in call('rescan')['active']
        call('rollback',addon=addon,backup=removed['backup'],sha256=h1)
    symlink=zipfile.ZipInfo('MRelay/link')
    symlink.external_attr=(stat.S_IFLNK|0o755)<<16
    for i,file in enumerate(['MRelay/../../escape','MRelay/CON.txt','MRelay/evil:stream','MRelay/lib/Node.py','MRelay/evil\\path',symlink]):
        name,pin=create('MRelay',10+i,file)
        if i==4:
            path=root/name
            path.write_bytes(path.read_bytes().replace(b'evil/path',b'evil\\path'))
            pin=hashlib.sha256(path.read_bytes()).hexdigest()
        reject('use',archive=name,sha256=pin)
    bad,h=create('MRelay',30,bad=True)
    reject('use',archive=bad,sha256=h)
    reject('use',archive='../fake.zip',sha256=h)
    state=call('rescan')
    assert len(state['rejected'])==7 and len(state['active'])==3 and len(state['archives'])==6
    print('UPDATE PASS',len(state['backups']),'backups')

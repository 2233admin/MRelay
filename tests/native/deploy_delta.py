import bpy,sys,tempfile,zipfile,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    folder=root/'profile'/'scripts'/'addons'
    folder.mkdir(parents=True)
    def run(tool,**kw):
        return mp.step(bpy.context,tool,**kw)['operation']
    for addon in ['MRelay','MESHmachine','MACHIN3tools']:
        for ver in (1,2):
            path=root/(addon+'.zip')
            code='bl_info='+repr(dict(name=addon,version=(1,0,ver),blender=(5,0,0)))+'\nraise RuntimeError'
            with zipfile.ZipFile(path,'w') as f:
                f.writestr(addon+'/__init__.py',code)
            pin=hashlib.sha256(path.read_bytes()).hexdigest()
            run('addon_use',library=tmp,archive=path.name,sha256=pin)
            opts=dict(library=tmp,addon=addon,sha256=pin,directory=str(folder))
            try:run('addon_deploy',**opts)
            except ValueError:pass
            else:raise AssertionError
            res=run('addon_deploy',confirm=True,**opts)
            assert (folder/addon/'__init__.py').read_text()==code
        ret=run('addon_revert',addon=addon,backup=res['backup'],directory=str(folder),confirm=True)
        assert ret['version']==[1,0,1] and ret['backup']
print('DEPLOY PASS')

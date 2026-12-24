"""Factory-mode integration test for proposal review and scene diagnostics."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import sys
import bpy

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
from MRelay import assistant_tools as a


def run(mode):
    assert bpy.ops.mrelay.tool(mode=mode) == {'FINISHED'}, mode


def reject(function, *args):
    try:
        function(*args)
    except (ValueError, OSError):
        return
    raise AssertionError(str(function))


def test_tools():
    ctx=bpy.context
    wm=ctx.window_manager
    with TemporaryDirectory(dir=Path(__file__).resolve().parent) as folder:
        wm.mrelay.root=folder
        base=Path(folder)
        mesh=bpy.data.meshes.new("bad")
        mesh.from_pydata([(0,0,0),(1,0,0),(2,0,0),(0,2,3)],[],[(0,1,2)])
        other=bpy.data.objects.new("Cube.001",mesh)
        ctx.scene.collection.objects.link(other)
        other.scale.x=-1
        run('inspect')
        report=json.loads(next((base/'reports').glob('*.json')).read_text(encoding='utf8'))
        assert report['issue_objects']==['Cube','Cube.001']
        for key in ['negative_scale','loose_vertices','zero_area_faces']:
            assert report['issues'][key]==['Cube.001']
        assert sorted(report['issues']['duplicate_name'])==['Cube','Cube.001']
        run('issues')
        assert len(ctx.selected_objects)==2
        proposals=base/'proposals'
        proposals.mkdir()
        p=dict(scene=ctx.scene.name,action='GROUND',objects=['Cube'])
        old=proposals/'old.json'
        old.write_text(json.dumps(p),encoding='utf8')
        os.utime(old,(1000,1000))
        new=proposals/'new.json'
        new.write_text(json.dumps(dict(p,action='SELECT',objects=['Cube.001'])),encoding='utf8')
        run('latest')
        assert len(ctx.selected_objects)==2
        run('select')
        assert ctx.selected_objects==[other]
        assert a.plan(ctx)=='SELECT'
        run('history')
        wm.mr_index=1
        run('load')
        reject(a.plan,ctx)
        run('select')
        assert ctx.selected_objects==[ctx.scene.objects['Cube']]
        run('apply')
        assert abs(ctx.scene.objects['Cube'].location.z-1)<1e-5
        for patch in [dict(action='exec'),dict(scene='Unknown'),dict(objects=['Cube','Cube']),
                      dict(objects=['Cube']*257),dict(objects=[42]),dict(objects=['A\nB']),
                      dict(script='print(1)'),dict(action=[])]:
            reject(a.validate,ctx,json.dumps(dict(p,**patch)))
        reject(a.validate,ctx,'{"scene":"Scene","action":"exec","action":"GROUND","objects":["Cube"]}')
        reject(a.load,ctx,'../escape.json')
        reject(a.load,ctx,'x:stream.json')
        (proposals/'big.json').write_bytes(b' '*65537)
        reject(a.load,ctx,'big.json')
        assert not wm.mr_plan
        print('MRELAY_TOOLS_PASS')


if __name__=='__main__':
    MRelay.register()
    try:
        test_tools()
    finally:
        MRelay.unregister()

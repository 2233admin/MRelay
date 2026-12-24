# SPDX-License-Identifier: GPL-3.0-only
import bpy,tempfile,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import modeling_plan as mp
ctx=bpy.context
def run(tool,**kw):
    r=mp.step(ctx,tool,**kw)
    assert r['passed'],str(r)[:300]
    return r['operation']
cube=ctx.object
run('save_plug',source=cube.name,name='Cube')
bpy.ops.mesh.primitive_cylinder_add(vertices=12)
run('save_plug',source=ctx.object.name,name='Round')
with tempfile.TemporaryDirectory() as tmp:
    def shelf(action,**kw):
        return run('plug_shelf',action=action,directory=tmp,**kw)
    shelf('add',library='A')
    shelf('put',source='Cube',name='Cap')
    shelf('add',library='B')
    shelf('put',source='Round',name='Cap')
    try:shelf('put',source='Cube',name='Cap')
    except ValueError:pass
    else:raise AssertionError('Duplicate in library')
    r=shelf('reload')
    assert len(r['added'])==2 and not shelf('reload')['added']
    assert r['previews']['A']['Cap']!=r['previews']['B']['Cap']
    for label in ['A','B']:
        image=bpy.data.images.load(shelf('preview',library=label,name='Cap')['thumbnail'])
        assert tuple(image.size)==(128,128)
        assert 0<sum(image.pixels[3::4])<128**2
        bpy.data.images.remove(image)
    assert list(shelf('move',library='B',index=0)['libraries'])==['B','A']
    shelf('rename',library='B',new_label='Round')
    for label,count in [('A',6),('Round',14)]:
        shelf('select',library=label)
        p=shelf('insert',name='Cap',target=cube.name,face=0,scale=.2)
        assert len(bpy.data.objects[p['object']].data.polygons)==count
    before=run('plugs')['entries']
    try:shelf('insert',name='Cap',target=cube.name,face=200)
    except ValueError:pass
    else:raise AssertionError('Invalid face accepted')
    assert run('plugs')['entries']==before
    thumb=Path(r['previews']['B']['Cap'])
    saved=thumb.read_bytes()
    thumb.write_bytes(saved[:80])
    try:shelf('reload')
    except ValueError:pass
    else:raise AssertionError('Invalid PNG digest accepted')
    thumb.write_bytes(saved)
    shelf('load',name='Cap',new_label='Copy')
    assert run('plugs')['entries']['Copy']==14
    shelf('reload')
    shelf('replace',source='Cube',name='Cap')
    assert shelf('reload')['changed']==[['Round','Cap']]
    shelf('delete',name='Cap')
    assert shelf('reload')['removed']==[['Round','Cap']]
    shelf('remove',library='Round')
    shelf('detach',library='A',name='Cap')
    assert shelf('clear')['libraries']=={}
    folder=Path(tmp)/'.mrelay-plugs'
    assert len(list(folder.glob('history-*.json')))>=6
    assert all(Path(p['Cap']).exists() for p in r['previews'].values())
    assert run('plugs')['entries']=={'Cube':6,'Round':14,'Copy':14}
MRelay.unregister()
print('LIBRARY ROWS PASS')

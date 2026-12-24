from pathlib import Path
import sys,bpy,tempfile,json
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import modeling_plan as mp
from MRelay.automation.canvases import _image,viewport
ctx=bpy.context

def op(action,**kw):
    return mp.step(ctx,'canvas',action=action,**kw)['operation']['active']

with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'fixture.png'
    img=bpy.data.images.new('fixture',width=32,height=32)
    img.filepath_raw=str(p)
    img.file_format='PNG'
    img.save()
    original=p.read_bytes()
    area,space=viewport(ctx)
    space.lens=33
    a=op('capture',path=str(p))
    ctx.scene['mr_ink_'+a]='[{"kind":"pen"}]'
    space.lens=50
    b=op('duplicate')
    assert space.lens==33 and ctx.scene['mr_ink_'+b]==ctx.scene['mr_ink_'+a]
    c=op('duplicate',ink=False)
    assert ctx.scene['mr_ink_'+c]=='[]'
    assert op('next')==a and op('previous')==c
    op('remove',uid=b)
    op('rename',uid=c,label='Variant')
    assert op('hide')==''
    assert op('switch',uid=a)==a
    path=Path(tmp)/'test.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(path),copy=True)
    bpy.ops.wm.open_mainfile(filepath=str(path),use_scripts=False)
    assert _image(ctx.scene,a).packed_file.data==original
    assert ctx.scene['mr_ink_'+a]=='[{"kind":"pen"}]'
    op('clear',uid=a)
    assert ctx.scene['mr_ink_'+a]=='[]'
    op('remove',uid=a)
    assert _image(ctx.scene,c).packed_file.data==original
    assert not op('remove',uid=c)
print('CANVAS PASS')

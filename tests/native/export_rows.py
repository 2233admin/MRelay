import bpy,sys,tempfile,zipfile,json
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation import art_ops as a
from MRelay.automation.modeling_plan import step
ctx=bpy.context
def go(tool,**params):
    report=step(ctx,'decal_'+tool,**params)
    assert report['passed'],report
    return report['operation']
def make(name,rgba,data):
    return a._write(name,np.broadcast_to(rgba,(8,8,4)),'test',non_color=data)['operation']['image']
def check(name,rgba):
    pix=a._read(name)[0,0]
    assert np.allclose(pix,rgba,atol=.006),(name,pix,rgba)
orm=make('orm',[.2,.4,.6,1],True)
base=make('color',[.3,.9,.1,.25],False)
args=dict(orm=orm,base=base,normal=orm,emission=base)
hdrp=go('engine_maps',preset='UNITY_HDRP',**args)['images']
check(hdrp['MaskMap'],[.6,.2,1,.6])
check(hdrp['Opacity'],[.25,.25,.25,1])
check(hdrp['Emission'],[.3,.9,.1,1])
urp=go('engine_maps',preset='UNITY_URP',**args)['images']
check(urp['MetallicSmoothness'],[.6,0,0,.6])
check(urp['Occlusion'],[.2,.2,.2,1])
ue=go('engine_maps',preset='UNREAL',**args)['images']
check(ue['NormalDX'],[.2,.6,.6,1])
check(ue['ORM'],[.2,.4,.6,1])
bpy.ops.mesh.primitive_plane_add(location=(5,0,0))
src=ctx.object
bpy.ops.mesh.primitive_plane_add(location=(5,0,-.1))
dst=ctx.object
channels=dict(base=base,orm=orm)
baked=go('bake_maps',target=dst.name,reference=src.name,channels=channels,width=8,height=8,dilation=1)
check(baked['images']['base'],[.3,.9,.1,.25])
assert bpy.data.images[baked['images']['orm']].colorspace_settings.name=='Non-Color'
tiles=go('channel_atlas',tiles={'A':channels,'B':channels},width=24,padding=2,dilation=1)
uv=lambda:[tuple(x.uv) for x in dst.data.uv_layers.active.data]
saved=uv()
applied=go('atlas_uv',target=dst.name,image=tiles['images']['base'],tile='B')
assert len(dst.data.uv_layers)==2 and uv()!=saved and dst.data.uv_layers.active.active_render
assert np.allclose(np.min(uv(),axis=0),tiles['texel_clamp']['B'][:2])
go('atlas_uv',target=dst.name,restore=True)
assert len(dst.data.uv_layers)==1 and uv()==saved and dst.data.uv_layers.active.active_render
bpy.context.view_layer.objects.active=dst
bpy.ops.object.mode_set(mode='EDIT')
bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.mesh.subdivide(number_cuts=2)
bpy.ops.object.mode_set(mode='OBJECT')
args=dict(target=dst.name,reference=src.name,channels=channels,width=8,height=8,limit=.3)
r=go('transfer',projection='OUTWARD',**args)
assert r['pixels']==64 and bpy.data.images[r['images']['orm']].colorspace_settings.name=='Non-Color'
assert go('transfer',projection='BOTH',**args)['pixels']==64
assert go('transfer',**args)['projection']=='NEAREST'
try:go('transfer',projection='INWARD',**args)
except ValueError as e:assert 'No surface' in str(e)
else:raise AssertionError
with tempfile.TemporaryDirectory() as td:
    path=str(Path(td)/'maps.zip')
    combined={**hdrp,'atlas':tiles['images']['base']}
    manifest=go('archive',action='EXPORT',channels=combined,path=path)['manifest']
    assert go('archive',path=path)['manifest']==manifest
    loaded=go('archive',path=path,action='IMPORT')['images']
    for k,n in loaded.items():
        assert np.allclose(a._read(n),a._read(combined[k]),atol=.006),(k,a._read(n)[0,0],a._read(combined[k])[0,0])
    assert json.loads(bpy.data.images[loaded['atlas']]['mrelay_texel_clamp'])==tiles['texel_clamp']
    bad=str(Path(td)/'bad.zip')
    with zipfile.ZipFile(path) as z,zipfile.ZipFile(bad,'x') as out:
        for name in z.namelist():
            out.writestr(name,z.read(name)+(b'x' if name=='00.png' else b''))
    try:go('archive',path=bad,action='IMPORT')
    except ValueError as e:assert 'checksum' in str(e)
    else:raise AssertionError
print('EXPORT_ROWS_OK')

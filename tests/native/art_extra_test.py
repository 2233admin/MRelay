from pathlib import Path
import tempfile,sys
import numpy as np
import bpy

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
import MRelay
MRelay.register()
from MRelay.automation import art_ops as art,art_extra as extra
ctx=bpy.context
bpy.ops.mesh.primitive_plane_add(size=2)
reference=ctx.object
bpy.ops.mesh.primitive_grid_add(x_subdivisions=5,y_subdivisions=7,size=2,location=(0,0,.1))
target=ctx.object
assert len(target.data.polygons)!=len(reference.data.polygons)
for obj in [target,reference]:
    layer=obj.data.uv_layers.active or obj.data.uv_layers.new()
    for loop in obj.data.loops:
        p=obj.data.vertices[loop.vertex_index].co
        u=(1+p.x)/2
        layer.data[loop.index].uv=(u if obj==reference else 1-u,(1+p.y)/2)
with tempfile.TemporaryDirectory() as d:
    root=Path(d)
    (root/'bad.png').write_bytes(b'no')
    pixels=np.zeros((16,16,4),dtype=np.float32)
    pixels[...,3]=1
    pixels[:,:8,0]=1
    pixels[:,8:,1]=1
    for key,bits in [('albedo',pixels),('roughness',1-pixels)]:
        bits[...,3]=1
        n=art._write(key,bits,'test')['operation']['image']
        art.export(ctx,n,root/('test_'+key+'.png'))
    result=extra.browse(ctx,d)['operation']
    assert result['skipped']==['bad.png']
    assert len(result['files'])==2
    files=[item['file'] for item in result['files']]
    try:extra.load(ctx,d,['../outside.png'])
    except ValueError:pass
    else:raise AssertionError()
    data=extra.load(ctx,d,files)['operation']['images']
    args={f['channel']:data[f['file']] for f in result['files']}
    try:extra.transfer(ctx,target.name,reference.name,args,width=16,height=16,limit=.01)
    except ValueError:pass
    else:raise AssertionError()
    bake=extra.transfer(ctx,target.name,reference.name,args,width=16,height=16,limit=.2)['operation']
    assert bake['pixels']==256 and abs(bake['max_distance']-.1)<1e-5
    outputs=bake['images']
    assert np.allclose(art._read(outputs['albedo']),pixels[:,::-1],atol=.01)
    assert np.allclose(art._read(outputs['roughness'])[...,:3],1-pixels[:,::-1,:3],atol=.01)
    print('Bake verified:',len(reference.data.polygons),'->',len(target.data.polygons),'faces',bake['pixels'],'texels',len(outputs),'maps')
MRelay.unregister()
print('ART EXTRA PASS')

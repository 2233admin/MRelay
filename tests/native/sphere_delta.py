import sys,math,bpy,json,mathutils
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation.extra_sphere import sphere_subdivision
ctx=bpy.context
ref=None
if '--reference' in sys.argv:
    ref=json.loads(Path(sys.argv[sys.argv.index('--reference')+1]).read_text())
for level in range(1,5):
    result=sphere_subdivision(ctx,level,unwrap='NONE',align_rotation=False)
    assert result['passed'],result
    m=ctx.object.data
    assert len(m.vertices)==6*4**level+2 and len(m.polygons)==6*4**level
    assert result['triangles']==12*4**level
    assert all(f.use_smooth for f in m.polygons) and not m.uv_layers
    assert all(abs(v.co.length-math.sqrt(3))<.0001 for v in m.vertices)
    if ref:
        points=ref['quadsphere.'+str(level)]['positions']
        tree=mathutils.kdtree.KDTree(len(points))
        for i,p in enumerate(points):
            tree.insert(p,i)
        tree.balance()
        matches=[tree.find(v.co) for v in m.vertices]
        error=max(k[2] for k in matches)
        print('DELTA',level,len(m.vertices),len(m.polygons),error)
        assert len(set(k[1] for k in matches))==len(points) and error<1e-5
ctx.scene.cursor.location=(1,2,3)
ctx.scene.cursor.rotation_euler.z=.3
for mode in ('CROSS','CUBIC','SPHERICAL','CYLINDRICAL'):
    r=sphere_subdivision(ctx,2,False,True,mode,2.3)
    m=ctx.object.data
    assert r['passed'] and len(m.uv_layers)==1 and not any(f.use_smooth for f in m.polygons)
    assert all(abs(v.co.length-2.3)<1e-5 for v in m.vertices)
    assert all(math.isfinite(k) for uv in m.uv_layers.active.data for k in uv.uv)
    assert abs(ctx.object.rotation_euler.z-.3)<1e-5
old=ctx.object
try:sphere_subdivision(ctx,5)
except ValueError:pass
else:raise AssertionError()
assert ctx.object==old
print('SPHERE PASS')

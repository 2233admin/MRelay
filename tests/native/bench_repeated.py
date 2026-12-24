# SPDX-License-Identifier: GPL-3.0-only
import bpy,sys,time,statistics
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.geometry import modeling
for shape in ('box','sphere','torus'):
    times=[]
    for rep in range(6):
        parts=[dict(shape=shape,position=[i,0,0],rotation=[0,0,0],size=[1,2,3],color=[(i%2),0,0]) for i in range(100)]
        t=time.perf_counter()
        obs=modeling.generate(bpy.context,parts)
        times.append(round(1000*(time.perf_counter()-t),2))
        assert len(set(o.data for o in obs))==100 and len(set(o.active_material for o in obs))==2
        assert all(len(o.data.materials)==1 and o.active_material.diffuse_color[0]==i%2 for i,o in enumerate(obs))
        mats=set(o.active_material for o in obs)
        meshes=[o.data for o in obs]
        bpy.data.batch_remove(obs+meshes+list(mats))
        bpy.context.view_layer.update()
    print('BENCH',shape,statistics.median(times[1:]),times)

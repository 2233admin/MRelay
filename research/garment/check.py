"""Crossing triangles of the solved garment, and how far they are from the edge of a piece.

blender -b solved.blend --python check.py -- FRAME
"""
import bpy,sys,numpy as np
from mathutils.bvhtree import BVHTree
s=bpy.context.scene; s.frame_set(int(sys.argv[-1])); dg=bpy.context.evaluated_depsgraph_get(); T={}
for o in bpy.data.objects:
    if o.type=='MESH' and len(o.data.polygons)>30 and 'Finished' not in o.name:
        e=o.evaluated_get(dg); m=e.to_mesh(); V=[tuple(o.matrix_world@v.co) for v in m.vertices]; F=[tuple(p.vertices) for p in m.polygons]; T[o.name]=(BVHTree.FromPolygons(V,F),F,V); e.to_mesh_clear()
n=list(T); print('## objects',len(n),'faces',sum(len(T[k][1]) for k in n if k!='Figure')); tot=0
for i,a in enumerate(n):
    for b in n[i:]:
        P=T[a][0].overlap(T[b][0])
        if a==b: P=[(p,q) for p,q in P if p<q and not set(T[a][1][p])&set(T[a][1][q])]
        if a==b=='Figure': continue
        if P: tot+=len(P); print('## crossing',a,b,len(P))
print('## total crossing triangle pairs',tot)
from mathutils.kdtree import KDTree
from collections import Counter
import re
R=[]                                                     # points on an edge of a piece: every seam but the two stitched-on lines runs there
for k in n:
    if k=='Figure': continue
    c=Counter(); 
    for f in T[k][1]:
        for a,b in zip(f,f[1:]+f[:1]): c[frozenset((a,b))]+=1
    R+=[T[k][2][v] for e,m in c.items() if m==1 for v in e]
kd=KDTree(len(R)); [kd.insert(p,i) for i,p in enumerate(R)]; kd.balance(); far=0; ds=[]
for i,a in enumerate(n):
    for b in n[i:]:
        if a==b=='Figure': continue
        for p,q in T[a][0].overlap(T[b][0]):
            if a==b and (p>=q or set(T[a][1][p])&set(T[a][1][q])): continue
            c=np.mean([T[a][2][v] for v in T[a][1][p]],axis=0); ds.append(kd.find(c)[2]*1000)
print('## mm from a piece edge: median %.1f max %.1f, over 13 mm: %d'%(np.median(ds),max(ds),sum(d>13 for d in ds)))

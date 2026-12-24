from m8optimizer import *
# Use adjacency on the traced strips. The pole fans have two exits, avoid chaining diagonals through them.
options8="""
 outer=np.isin(rm,loops[-1]).any(1)
 around=np.isin(rm,loops[-1]).all(1)
 anchor=np.isin(rm,loops[-2]).any(1)
 side=np.isin(rm,loops[-1][2:6]).any(1)
 vertical=np.isin(rm,loops[-1][3]).any(1)&~around&~anchor
 for idx,limit,gain in [(outer,.195,2.),(around,.169,4.),(anchor,.135,2.4),(side,.164,3.7),(vertical,.17,4.2)]:
  edge_gain[idx]=np.maximum(edge_gain[idx],stiff8*gain)
  edge_limit[idx]=np.minimum(edge_limit[idx],limit*th8)
"""
ns8.update(loops=lIDs)
src8=code8.replace(" edge_gain[rail]=kk*4.9;edge_limit[rail]=.367"," edge_gain[rail]=kk*4.9;edge_limit[rail]=.367\n"+options8)
exec(src8,ns8)
a82=toq(readface('shade8a2')['co'])
def fin8(k=850,threshold=1.,strength=465.,orig=v80):
 ns8.update(stiff8=k,th8=threshold)
 return solve8(orig,intensity=strength)
def result8(v):
 print('peakΔ',round(np.linalg.norm(v-a82,axis=-1).max(),3),'moved',int(sum(np.linalg.norm(v-a82,axis=-1)>.0002)))
 showmetric(v)


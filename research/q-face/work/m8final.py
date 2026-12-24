from m8balance import *
more="""
 nearby8=np.isin(rm,sel8).any(1)
 nearby8=nearby8&(edge_limit>.202)
 edge_gain[nearby8]=np.maximum(force8,edge_gain[nearby8])
 edge_limit[nearby8]=np.minimum(edge_limit[nearby8],.357)
 lin8=np.isin(rm,np.r_[loops[1],loops[2],loops[3],loops[4]]).all(1)
 edge_gain[lin8]=np.maximum(edge_gain[lin8],6700.)
 edge_limit[lin8]=np.minimum(edge_limit[lin8],.101)
"""
ns8.update(sel8=sel8)
codeD=codeC.replace(" def value(u):",more+"\n def value(u):")
exec(codeD,ns8)
def fit8(w=7,force=720,s=785):
 ns8.update(force8=force)
 return align8(w,3100,.866,s)


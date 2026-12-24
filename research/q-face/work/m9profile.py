from m9shape import *
ref9=np.array([[95.383, 95.398, 95.225, 94.875, 94.635, 94.382, 93.936, 93.286, 92.57, 91.743, 90.846, 89.824, 88.628, 87.239, 85.811, 84.312, 82.627, 80.747, 78.758, 76.661], [95.969, 95.836, 95.702, 95.434, 95.127, 94.807, 94.394, 93.902, 93.224, 92.305, 91.296, 90.324, 89.278, 88.167, 86.817, 85.111, 83.18, 81.245, 79.151, 76.816]])
h9=np.arange(250.,289.,2.)
ev9=np.unique(np.sort(np.column_stack([F.ravel(),np.roll(F,1,axis=1).ravel()]),axis=1),axis=0)
ev9=ev9[~np.isin(R[ev9],np.r_[709:782,1071:1151,1186:1248]).any(1)]
def side9(v,z=h9):
 m,n=v[ev9,1:].transpose(1,0,2)
 lo=m[:,1,None];hi=n[:,1,None]
 mask=((lo>z)!=(hi>z))
 a=(z-lo)/np.where(mask,hi-lo,1.)
 value=np.where(mask,m[:,0,None]+(n[:,0]-m[:,0])[:,None]*a,-1.e5)
 b=value.argmax(0);k=np.arange(len(z))
 return value[b,k],ev9[b],a[b,k]
i90=toq(readface("oral9i0")["co"])


from qG1 import *
v6a=toq(readface('qal6')['co'])
# Inverse projection of contour marks, using the fixed orthographic camera matrices.
def sample_lines(p):
 side=[]
 for cx,cy,profile,under in [(723.427,2.36,A,AJ),(1783.573,1.36,B,BJ)]:
  for x,y in profile:
   H=(y-cy)/.98876;D=abs(x-cx)/.98876
   side.append((H,D))
 return side
def align(V,alpha=1.,pressure=.9):
 x,d,h=V.T;g=V.copy()
 def bump(a,b,c,r):return np.exp(-((x-a)/c)**2-((h-b)/r)**2)
 # Displace a broad support, then project the active silhouette edges onto both curves.
 dd=1.88*bump(24,263,14,13)+2.94*bump(25,280,14,9)+1.4*bump(32,274,13,11)
 dd+=.92*bump(20,289,19,6)+1.92*bump(6,249,14,7)+.67*bump(0,260,12,9)
 dd-=1.28*bump(3,241,10,3)+.94*bump(11,266,7,6)
 mask=smooth((x-6)/15)+smooth((18-x)/12)*(1-smooth((h-260)/11))+smooth((16-x)/11)*smooth((h-277)/8)
 dd*=np.clip(mask,0,1)
 sel=((R<693)&(h>227)&(h<298)&(d>2)&(x<=79))|((R>=1300)&(R<=1357))|((R>=1154)&(R<=1176))|((R>=1022)&(R<=1028))|((R>=1042)&(R<=1048))
 opt=np.where(sel&~np.isin(R,[1170,1171,1177,1178,1161,1162,300,571,572,423,386,417,1155]))[0]
 g[opt,1]+=alpha*dd[opt]
 g[I[355],1:]=[95.09,249.71];g[I[1320],1:]=[94.73,251.8]
 g[I[1310],1:]=[88.79,245.34];g[I[325],1:]=[82.19,240.38]
 g[I[356],1:]=[94.68,250.04];g[I[1321],1:]=[94.2,252.28]
 g[I[1311],1:]=[89.36,246.13];g[I[1317],1:]=[92.71,255.06]
 g[I[1307],1:]=[90.65,258.52];g[I[385],1]=89.24
 g[I[416],1]=87.29
 z=np.where(h>276,1.,.5)*np.exp(-((x-52)/12)**2-((d-32)/24)**2)
 g[opt,2]+=.81*z[opt]
 st=np.full_like(V,[.69,1.16,.97])
 st[(R>=1022)&(R<=1048)]=[1.4,2.,1.62]
 st[(R>=1042)&(R<=1048)]=[3.,3.5,3.]
 st[(R>=1300)&(R<1350)]=[1.02,1.21,1.09]
 st[(R>=1154)&(R<=1176)]=[1.,1.48,1.03]
 st[I[[355,1320,1310,325,1317,1307,385,416,1154]]]=[2.,4.1,3.44]
 st[I[[356,1321,1311,1316]]]=[1.31,2.67,1.5]
 st[(h>286)&(d<51)]*=1.5
 def rules(v,add):
  flowrules(v,add,opt,.58)
  for i in opt:
   t=list(graph[i]);l=np.r_[i,t];w=np.r_[.5,np.full(len(t),.5/len(t))]
   add(l,w,w@g[l],[.45,.77,.46])
  # Project with actual linear edge interpolation on the unsubdivided mesh.
  def touch(axis,Y,ind,reference,weight):
   a,c=v[edges].transpose(1,0,2)
   hit=(a[:,axis]>Y)!=(c[:,axis]>Y)
   if not hit.any():return
   t=(Y-a[hit,axis])/(c[hit,axis]-a[hit,axis]);val=(1.-t)*a[hit,ind]+t*c[hit,ind]
   k=val.argmax();j=edges[hit][k];w=np.array([1.-t[k],t[k]])
   delta=(reference-val[k]);goal=w@v[j];goal[ind]+=np.clip(delta,-3.,3.)
   add(j,w,goal,np.eye(3)[ind]*weight)
  for y,z in sample_lines(v):
   if 234<=y<=290:touch(2,y,1,z,pressure*(1.24 if y<258 else .96))
  for xx,yy in fr:
   if 38<abs(xx)<69:touch(0,abs(xx),2,yy,1.37)
 return soften_mid(1.34,g,opt,st,rules,1.73,4)


from m10start import *
from scipy.interpolate import RectBivariateSpline,CubicSpline
origin11=readface('seam10y0')
ref11=toq(origin11['co'])
lip11=toq(origin11['lip'])
s11=np.r_[325:332,355:362,385:392,416:423,446:450,475:482,507:514,539:546,571:576,1023:1028,1154:1163,1170:1179,1186:1195,1202:1211,1218:1227,1234:1243,1247:1250,1301:1308,1310:1318,1320:1322]
mov11=np.flatnonzero(np.isin(R,s11))
def softstep(a,b,x):
 g=np.clip((x-a)/(b-a),0.,1.)
 return g*g*(3-2*g)
heights=np.array([230,235,240,245,250,254,258,262,266,270,274,278,282,286,290,294,298.])
width=np.arange(0.,66.,6.)
# Symmetric head meridians. Keep the nose small; the lip rests on the anterior face.
rows=np.array([
[79.5,78.4,75.,72.,68,64,62,60,58,55,51],
[80.0,79.,76.,73.,69,66,63,61,58,56,53],
[83.7,83.,81.2,78.,74.,70,67,64,61,58,54],
[89.4,88.9,87.,84.,80.8,76.1,71,66.2,62.,58,54],
[93.45,93.1,91.9,90.,87.1,83.,77.9,72.9,66.7,60,55],
[94.65,94.35,93.45,92.,89.9,86.6,82.2,77.1,70.,63.7,56.5],
[94.1,93.91,93.23,92.07,90.5,87.9,84.3,79.6,73.,65.5,57.5],
[93.,92.84,92.28,91.32,89.87,87.73,84.47,79.99,74.27,66.3,57.1],
[91.45,91.26,90.71,89.86,88.57,86.56,83.64,79.35,73.68,65.8,56.2],
[89.42,89.22,88.66,87.75,86.47,84.52,81.85,77.95,72.16,64.5,53.4],
[87.05,86.81,86.14,85.11,83.72,81.82,79.08,75.03,69.7,61.6,49.6],
[84.18,83.89,83.04,81.80,80.25,78.22,75.17,71.0,65.6,56.9,44.2],
[80.65,80.32,79.37,77.97,76.03,73.61,70.29,65.95,60.2,51.,38.5],
[76.13,75.76,74.67,73.,70.63,67.58,63.75,59.,52.5,42.,29.],
[70.54,70.10,68.74,66.57,63.7,60.53,56.15,50.,42.,31.,15.],
[63.,62.5,60.9,58.5,55.,50.5,45.5,39.,28.,15.,2.],
[53.2,52.4,50.6,47.4,43.,38.6,31,22,11.,2.,-4.],
])
def deflect11(table=rows):
 X=np.r_[-width[:0:-1],width];C=np.c_[table[:,:0:-1],table]
 return RectBivariateSpline(heights,X,C)
def newvol(z=ref11,guide=None,shift=-1.78,amount=1.,air=0.,oral=.0):
 if guide is None:guide=deflect11()
 dst=z.copy();sel=mov11
 tx=dst[sel].copy()
 for j,k in enumerate([1,1,1,.88,.52,.11]):
  tx[np.isin(sel,L8[j]),2]+=shift*k
 tx[np.isin(R[sel],[1247,1248,1249]),2]+=shift
 x,d,h=tx.T
 weight=softstep(60.2,39.,x)*softstep(297.75,286.,h)*softstep(235.,247.5,h)
 weight*=np.where(np.isin(R[sel],np.r_[1023:1028]),.79,1.)
 surface=guide.ev(h,x)
 target=surface+air*np.exp(-(x/24.)**2-((h-268)/13.)**2)
 target+=oral*np.exp(-(x/10.)**2-((h-272)/5.)**2)
 tx[:,1]+=weight*(target-d)
 dst[sel]=z[sel]+amount*(tx-z[sel])
 return dst
def makelip11(v,shift=-1.78,dist=.135):
 p=lip11.copy();p[:,2]+=shift
 p[:,1]=contact(v,p)+dist
 return p
def export11(v,name,lip0=None,orig=ref11):
 p=origin11.copy()
 p['co']=native(v)
 t=makelip11(v) if lip0 is None else lip0
 p['lip']=native(t)
 (b/(name+'.json')).write_text(json.dumps(p),encoding='utf8')
 diff=np.linalg.norm(np.array(native(orig),np.float32)-np.array(p['co'],np.float32),axis=1)
 print('moved',int(sum(diff>.000002)),round(float(diff.max()*100),2),'lip',np.round(abs(t-lip11).max(0),3))
def quality11(z):
 p=z[F];e=unit(np.roll(p,-1,axis=1)-p)
 n=unit(np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]))
 m=np.cross(e,np.roll(e,-1,axis=1))
 val=(m*n[:,None,:]).sum(-1).min(1)
 active=np.isin(F,mov11).any(1)
 ns=unit(m)
 twist=degrees((ns[:,:2]*ns[:,2:]).sum(-1)).max(1)
 print('corner',[(R[F[i]].tolist(),round(float(val[i]),3))for i in np.argsort(val)[:3]])
 print('twist',[(R[F[i]].tolist(),round(float(twist[i]),2))for i in np.argsort(-twist*active)[:4]])
 print('angles',[(p,round(float(a),1))for p,a in sorted(dihed(z).items(),key=lambda t:-t[1])if any(i in s11 for i in p)][:6])


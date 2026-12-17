from q7final import *
r8=readface("round7");base8=toq(r8["co"])
def normals8(q):
 f=q[F];a=unit(np.roll(f,1,axis=1)-f)
 b=unit(np.roll(f,-1,axis=1)-f)
 alpha=np.arccos(np.clip((a*b).sum(2),-.9999999,.9999999))
 n=unit(np.cross(f[:,2]-f[:,0],f[:,3]-f[:,1]))
 total=np.zeros_like(q)
 np.add.at(total,F,(n[:,None,:]*alpha[:,:,None]))
 total[q[:,0]==0,0]=0.
 return unit(total)
def view8(q,az,el,L=(.52,-.80,.39),size=332,wid=141,center=(0,79,258)):
 a,e=np.deg2rad([az,el])
 s,c,sl,cl=np.sin(a),np.cos(a),np.sin(e),np.cos(e)
 inv=np.array([[c,-s,0.],[sl*s,sl*c,cl],[cl*s,cl*c,-sl]])
 n=normals8(q)
 pix=np.zeros((size,size,3));pix[:]=[42,43,47]
 zbuf=np.full((size,size),-1e6)
 for sign in [-1,1]:
  co=((q*[sign,1,1]-center)@inv.T)*size/wid+[size/2,size/2,0.]
  nm=(n*[sign,1,1])@inv.T
  ok=(((co[F,:2].max(1)>=0)&(co[F,:2].min(1)<size)).all(-1))&(nm[F,2].max(1)>.0)
  for abc in [F[ok][:,[0,1,2]],F[ok][:,[2,3,0]]]:
   for ii in abc:
    p=co[ii];nx=nm[ii]
    xl,yl=np.maximum(np.floor(p[:,:2].min(0)).astype(int),0);xh,yh=np.minimum(np.ceil(p[:,:2].max(0)).astype(int)+1,size)
    if xl>=xh or yl>=yh:continue
    y,x=np.mgrid[yl:yh,xl:xh];u=p[1]-p[0];v=p[2]-p[0];div=u[0]*v[1]-u[1]*v[0]
    if abs(div)<1.e-9:continue
    px=x+.5-p[0,0];py=y+.5-p[0,1]
    t=(px*v[1]-py*v[0])/div;j=(u[0]*py-u[1]*px)/div
    z=p[0,2]+u[2]*t+v[2]*j
    valid=(t>=-1.e-7)&(j>=-1.e-7)&(t+j<=1.000001)&(z>=zbuf[y,x])
    if not valid.any():continue
    y=y[valid];x=x[valid]
    zbuf[y,x]=z[valid]
    m=unit(nx[0]+(nx[1]-nx[0])*t[valid,None]+(nx[2]-nx[0])*j[valid,None])
    light=m@np.array(L);l2=m@np.array([-.72,-.47,.48])
    val=np.clip(115+95*light+31*l2+15*np.maximum(m[:,2],0.)**5,26,238)
    pix[y,x]=val[:,None]*[1.04,1.0,.962]
 return pix.astype(np.uint8)
def diag8(names,views,stem="q8_normals",**kw):
 from PIL import Image
 plate=np.vstack([np.hstack([view8(toq(readface(name)["co"]),*pair,**kw)for pair in views])for name in names])
 Image.fromarray(plate).save(b/(stem+".png"))


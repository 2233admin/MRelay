from q7nose import *
n7=toq(readface('nose7b0')['co'])
gids7=np.r_[327:331,357:362,387:392,418:422,446:449,476:481,508:513,1024:1027,1304,1305,1306,1156:1162,1172:1177]
fids7=I[gids7]
bx={418:-1.55,387:-.72,1156:-1.1,1157:-1.83,1158:-3.16,1159:-1.22,1160:-.63,358:-.94,388:-1.16,
 419:-.47,389:-.85,359:-.35,446:.12,478:.25,360:-1.45,390:-1.25,420:-1.35,447:-1.24,479:-1.1,361:-1.8,391:-2.35,421:-2.14,448:-1.91,480:-1.82,330:-1.1,331:-1.05}
bh={1156:.63,1157:.05,1158:1.12,1159:.38,1160:-.27,418:-.08,387:-.11,422:-.19,446:.32,478:.25}
rw={1156:-.61,1157:-.5,1158:-.85,1159:-.47,1160:-.22,388:-.25,358:.04,419:.27,446:.13,478:.26,479:2.1,420:1.91,447:1.84,390:1.68,360:1.3,361:3.8,391:4.1,421:3.94,448:3.59,480:3.42,330:1.25,331:2.48,511:.83,512:1.42,1024:.72}
def desire7(src,amp):
 p=chart(src);dest=p.copy()
 for j in gids7:dest[I[j]]+=np.array([bx.get(j,0.),bh.get(j,0.),rw.get(j,0.)])*amp
 v=src.copy();v[fids7]=back(dest[fids7])
 return v
s7=s2.replace(" def value(u):",""" # Local limits on the real hinge lines from lip commissure to cheekbone.
 def line(ids):
  return np.isin(rm,ids).all(1)
 band0=line([358,388,1157,1158,1159,1160])
 band1=line([359,389,419,446,478,510])
 band2=line([360,390,420,447,479,511])
 band3=line([361,391,421,448,480,512])
 fold0=line([357,387,418,1156])
 edge_gain[band0]=kk*6.8;edge_limit[band0]=.17
 edge_gain[band1]=kk*6.6;edge_limit[band1]=.281
 edge_gain[band2]=kk*4.7;edge_limit[band2]=.291
 edge_gain[band3]=kk*.6;edge_limit[band3]=.285
 edge_gain[fold0]=kk*2.8;edge_limit[fold0]=.201
 edge_gain[np.isin(rm,[1172,1173,1174,1175]).any(1)]=kk*1.5
 edge_limit[np.isin(rm,[1172,1173,1174,1175]).any(1)]=.146
 ridge=np.isin(rm,[328,357,358,387,1304,1305,1306]).all(1)
 edge_gain[ridge]=kk*3.3;edge_limit[ridge]=.345
 edge_limit[band3]=.307
 def value(u):""").replace("penalty[region]+=9000.","penalty[region]+=7700.")
ctx7=ns2.copy();exec(s7,ctx7)
def solvecheek(amp=.72,k=204.,ct=3.6,steps=4):
 target=desire7(n7,amp)
 st=np.full_like(n7,[.71,.96,1.08])
 st[I[[327,330,357,476,480,512,1024,1025,1026]]]*=2.4
 st[I[[508,509,510,1304,1305,1306]]]*=4.85
 st[I[np.r_[1172:1177]]]=[27.,56.,53.]
 ctx7['kk']=k
 def guides(v,add):
  flowrules(v,add,fids7,.59)
  for j in gids7:
   i=I[j]
   if j in [387,358,388,1157,446,478,477,418,1158,1159,479,419,509,510]:
    # Protect the lateral envelope, along the normal of the two side projections.
    strength=ct if j in [387,358,388,446,478,477,509]else ct*.46
    pin=n7[i].copy()
    if j in [388,358,477,478,446,1157,419]:
     pin[1]+={388:.15,358:.38,477:.31,478:.52,446:.51,1157:.18,419:.11}[j]
     pin[2]+= .2 if j in [477,478,446]else 0.
    if j in [1157,419]:strength*=1.43
    add(np.array([i]),np.ones(1),pin,[.46,strength,strength*.82])
   if j in bx or j in rw:
    add(np.array([i]),np.ones(1),target[i],[1.21,.81,1.01])
   if j in [1172,1173,1174,1175,1176]:add(np.array([i]),np.ones(1),n7[i],[5.83,10.55,10.5])
 return ctx7['soften_mid'](1.,n7,fids7,st,guides,1.,steps)
def detail7(v):
 d=dihed(v)
 def detail(line):return np.round([d.get(tuple(sorted([a,b]))) for a,b in zip(line,line[1:])],1)
 print('outer',detail([358,388,1157,1158,1159,1160]),'cheek',detail([359,389,419,446,478,510]),'wing',detail([360,390,420,447,479,511]))
 p=v[F];n=unit(np.cross(p[:,2]-p[:,0],p[:,3]-p[:,1]));e=unit(np.roll(p,-1,axis=1)-p)
 ct=np.cross(e,np.roll(e,-1,axis=1));ns=unit(ct)
 twist=degrees((ns[:,:2]*ns[:,2:]).sum(-1)).max(1)
 corner=(ct*n[:,None,:]).sum(-1).min(1)
 mask=np.isin(R[F],gids7).any(1)
 i=np.argmax(twist*mask)
 print('twist, corner',np.round([np.mean(twist[mask]**2)**.5,twist[i],corner[mask].min()],2),R[F[i]])
 print('peak outer',np.round(max(a for (i,j),a in d.items() if 1154<=i<=1162 or 1154<=j<=1162),2),'inside',np.round(max(a for (i,j),a in d.items()if 1170<=i<=j<=1250),2))


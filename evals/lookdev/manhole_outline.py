# SPDX-License-Identifier: GPL-3.0-only
"""The manhole's relief as layered outlines, traced from the straightened picture. Units: plate radius 1."""
import json, math
from pathlib import Path
import numpy as np
from shapely.geometry import Polygon, LineString, Point, box, MultiPolygon
from shapely.ops import unary_union as U
from shapely import affinity as A
rng=np.random.default_rng(4); W=.011
items=[]   # (silhouette, ridges, pocket colour) from back to front
def smooth(p,n=8,close=True):
    p=np.array(p,float); m=len(p); o=[]
    for i in range(m if close else m-1):
        a,b,c,d=(p[(i+k)%m] if close else p[min(max(i+k,0),m-1)] for k in(-1,0,1,2))
        for t in np.linspace(0,1,n,endpoint=False): o.append(.5*(2*b+(c-a)*t+(2*a-5*b+4*c-d)*t*t+(3*b-a-3*c+d)*t**3))
    if not close: o.append(p[-1])
    return [tuple(q) for q in o]
def rim(s,w=W): return s.difference(s.buffer(-w))
def line(p,w=W,curve=True): return LineString(smooth(p,close=False) if curve and len(p)>2 else p).buffer(w/2)
def item(sil,extra=(),tint=None,w=W):
    sil=sil.buffer(0); items.append((sil,U([rim(sil,w),*extra]).intersection(sil),tint))
def leaf(a,b,fat=.3,vein=True,bend=0.):
    a,b=np.array(a),np.array(b); d=b-a; n=np.array([-d[1],d[0]]); c=lambda t,s:a+d*t+n*(s+bend*math.sin(math.pi*t))
    pts=[c(t,fat*math.sin(math.pi*t**.8)*(1-t**6)) for t in np.linspace(0,1,14)]+[c(t,-fat*math.sin(math.pi*t**.8)*(1-t**6)) for t in np.linspace(1,0,14)[1:-1]]
    item(Polygon(pts),[line([c(.0,0),c(.4,0),c(.78,0)],.008)] if vein else [])
def star(x,y,r,turn=0,tint='Rust',n=5,inner=.52):
    """A lily-like flower: pointed petals round a cup."""
    pts=[]
    for k in range(2*n):
        a=turn+math.pi*k/n; q=r*(1 if k%2==0 else inner)*rng.uniform(.92,1.08); pts.append((x+q*math.cos(a),y+q*math.sin(a)))
    cup=[line([(x+.36*r*math.cos(turn+a),y+.36*r*math.sin(turn+a)) for a in np.linspace(.3,3.6,7)],.010),line([(x,y),(x+.3*r*math.cos(turn+1.9),y+.3*r*math.sin(turn+1.9))],.012)]
    cup+=[line([(x+.42*r*math.cos(turn+a),y+.42*r*math.sin(turn+a)),(x+.62*r*math.cos(turn+a),y+.62*r*math.sin(turn+a))],.006) for a in np.arange(n)*2*math.pi/n]
    item(Polygon(pts).buffer(.012).buffer(-.012),cup,tint)
def bloom(x,y,r,turn=0,n=5,open_=True):
    """A flower of notched petals, no two alike, each with a pocket of its own."""
    ps=[]
    for k in range(n):
        a=turn+2*math.pi*k/n+rng.normal(0,.09); q=r*rng.uniform(.88,1.12); w=rng.uniform(.38,.52)
        half=[(.16,.05),(.45,w*.85),(.78,w),(.98,w*.62),(1.02,.16),(.90,0)]; pts=smooth([(u*q,v*q) for u,v in half]+[(u*q,-v*q) for u,v in half[-2::-1]],5)
        ps.append(A.translate(A.rotate(Polygon(pts).buffer(0),a,origin=(0,0),use_radians=True),x,y))
    order=list(rng.permutation(n)); seen=[]
    for k in order: seen.append(ps[k].difference(U(seen).buffer(W*.25)) if seen else ps[k])
    core=Point(x,y).buffer(r*.20); sil=U([*ps,core]).buffer(.003).buffer(0)
    item(sil,[*[p.difference(p.buffer(-W*1.05)) for p in seen],core])
# --- clouds
item(Polygon(smooth([(-.345,.67),(-.335,.625),(-.30,.605),(-.25,.61),(-.20,.59),(-.15,.59),(-.10,.605),(-.07,.585),(-.03,.60),(-.01,.635),(-.02,.67),(-.075,.68),(-.08,.72),(-.13,.745),(-.19,.735),(-.21,.715),(-.25,.73),(-.29,.72),(-.30,.685)])),[line([(-.085,.667),(-.05,.665),(-.025,.645)],.009)])
item(Polygon(smooth([(-.53,.49),(-.48,.525),(-.40,.535),(-.33,.50),(-.295,.455),(-.24,.45),(-.19,.41),(-.165,.35),(-.155,.29),(-.18,.255),(-.23,.245),(-.29,.265),(-.34,.255),(-.45,.30)])),[line([(-.225,.35),(-.19,.355),(-.17,.325),(-.18,.285)],.009),line([(-.295,.455),(-.325,.44)],.012)])
# --- left bush: stems and leaves first, flowers on top
item(Polygon([(-.86,.125),(-.69,.105),(-.67,.05),(-.86,.075)]),[line([(-.86,.105),(-.70,.085)],.008,False)])
for a,b,f in (((-.55,.20),(-.77,.17),.16),((-.45,.25),(-.255,.12),.24),((-.52,.21),(-.33,.11),.17),((-.63,.42),(-.74,.35),.25),((-.60,.10),(-.63,-.06),.18),((-.62,-.08),(-.75,-.03),.25),((-.60,-.12),(-.78,-.12),.24),((-.60,-.16),(-.77,-.24),.22),((-.52,-.24),(-.72,-.34),.2),((-.50,-.24),(-.38,-.36),.26),((-.55,-.25),(-.67,-.42),.2),((-.52,-.45),(-.66,-.47),.25),((-.52,-.54),(-.43,-.68),.22),((-.55,-.52),(-.61,-.62),.25),((-.45,-.55),(-.33,-.62),.2),((-.46,.02),(-.38,.06),.25)): leaf(a,b,f)
for p in ([(-.63,.18),(-.61,.05),(-.63,-.08),(-.60,-.22),(-.53,-.32)],[(-.53,.22),(-.52,.10),(-.56,.0)],[(-.45,-.2),(-.50,-.3),(-.53,-.45),(-.49,-.58)]): item(line(p,.022),w=.007)
star(-.62,.36,.105,.4); star(-.52,.12,.07,.9,None); star(-.485,.375,.125,.2); star(-.57,.27,.075,1.3,None); star(-.46,.255,.075,.5,None)
star(-.57,-.055,.09,.3); star(-.52,-.15,.085,.8,None); star(-.43,-.025,.115,.1); star(-.45,-.16,.07,.2,None); star(-.375,-.15,.09,.35)
star(-.66,-.10,.07,.2,None); star(-.50,-.37,.115,.15); star(-.485,-.505,.10,.5,None); star(-.57,-.46,.06,.2,None)
# --- right bush
for a,b,f in (((.27,.60),(.135,.655),.25),((.27,.58),(.18,.50),.28),((.26,.62),(.22,.755),.25),((.30,.63),(.38,.72),.25),((.29,.26),(.185,.315),.26),((.30,.26),(.215,.165),.28),((.43,.02),(.32,.115),.24),((.42,.01),(.31,-.065),.30),((.43,.0),(.41,-.14),.27),((.62,-.18),(.465,-.20),.24),((.66,-.21),(.565,-.245),.26),((.70,-.24),(.60,-.265),.3),((.73,.19),(.705,.335),.27),((.77,.19),(.785,.28),.22),((.60,-.04),(.64,-.115),.3),((.55,.0),(.51,-.08),.3)): leaf(a,b,f)
for p in ([(.29,.60),(.37,.42),(.47,.27),(.60,.10)],[(.33,.50),(.42,.40),(.48,.28),(.55,.14)],[(.45,.22),(.53,.14),(.60,.07),(.66,-.02),(.75,-.07)],[(.70,-.02),(.75,.06),(.74,.20)]): item(line(p,.024),w=.008)
item(Polygon([(.67,-.045),(.86,-.085),(.86,-.17),(.655,-.135)]),[line([(.695,-.075),(.695,-.125)],.009),line([(.695,-.075),(.86,-.112)],.009),line([(.695,-.122),(.86,-.150)],.009)])
for a,b,f in (((.36,.42),(.25,.45),.25),((.38,.40),(.27,.37),.25),((.52,.45),(.60,.50),.25),((.55,.16),(.45,.20),.2),((.58,.14),(.68,.13),.28),((.62,.27),(.72,.42),.22),((.48,-.02),(.60,.02),.26),((.66,-.02),(.60,-.10),.26)): leaf(a,b,f)
for x,y,r,t in ((.325,.57,.115,.2),(.45,.51,.115,.7),(.335,.40,.120,.9),(.50,.385,.105,.1),(.385,.225,.120,.35),(.615,.31,.115,.6),(.50,.13,.095,.4),(.655,.115,.120,.3),(.775,.02,.110,.25),(.56,-.02,.090,.2),(.735,-.215,.115,.31)): bloom(x,y,r,t)
item(Point(.745,-.225).buffer(.028),[line([(.745,-.225),(.745+.03*math.cos(a),-.225+.03*math.sin(a))],.007,False) for a in np.arange(5)*1.2566+.9],w=.003)
# --- wall and brickwork; the mortar stands up and the bricks lie in pockets
field=Point(0,0).buffer(.835,quad_segs=64); slope=-.105; up=lambda x,y:(x,y+slope*x)
wall=Polygon([up(-.47,-.43),up(-.22,-.43),up(-.22,-.42),up(.15,-.42),up(.60,-.43),up(1,-.44),up(1,-1),up(-1,-1),up(-.72,-.62)]).intersection(field)
bush=U([s for s,_,_ in items]); pockets=[]; tints=[]
rust=[(.16,-.56),(.36,-.54),(.48,-.555),(.235,-.625),(.355,-.64),(.205,-.72),(-.21,-.62)]
for r in range(8):
    y=-.483-.0605*r
    for c in range(-7,9):
        x=c*.122+(r%2)*.061+.045; b=Polygon([up(x-.052,y-.022),up(x+.052,y-.022),up(x+.052,y+.022),up(x-.052,y+.022)]).intersection(wall.buffer(-.012)).buffer(-.004).buffer(.004)
        if b.area>4e-4: pockets.append(b)
for q in rust: tints.append(min(pockets,key=lambda b:b.centroid.distance(Point(q))))
walltop=Polygon([up(.13,-.425),up(.78,-.425),up(.78,-.447),up(.13,-.447)]).intersection(field)
pockets=[p.difference(walltop.buffer(.004)) for p in pockets]; items.append((wall,wall.difference(U(pockets)),('Rust',tints)))
item(walltop,w=.007)
# --- tower
quad=lambda x0,x1,y0,y1:Polygon([up(x0,y0),up(x1,y0),up(x1,y1),up(x0,y1)])
def panel(sil,holes,dark=None): items.append((sil,sil.difference(U(holes)),('Deep',holes) if dark else None))
panel(quad(-.275,.115,-.595,-.405),[quad(-.185,.040,-.44,-.418),quad(-.185,.040,-.475,-.448),quad(-.185,.040,-.512,-.483),quad(-.262,.095,-.548,-.522),quad(-.262,.095,-.58,-.556)],True)
panel(quad(-.275,-.195,-.52,-.405),[quad(-.25,-.205,-.455,-.42),quad(-.25,-.205,-.51,-.467)]); panel(quad(.045,.11,-.52,-.405),[quad(.055,.095,-.455,-.42),quad(.055,.095,-.51,-.467)])
panel(quad(-.29,-.20,-.405,-.275),[quad(-.277,-.215,-.392,-.29)],True); panel(quad(.105,.195,-.42,-.285),[quad(.12,.18,-.405,-.30)],True)
panel(quad(-.195,.105,-.405,-.265),[quad(-.18,-.065,-.33,-.283),quad(-.18,-.065,-.392,-.343),quad(-.05,.09,-.33,-.283),quad(-.05,.09,-.392,-.343)],True)
item(quad(-.215,.135,-.265,-.215),[line([up(-.21,-.24),up(.13,-.24)],.008,False)])
panel(quad(-.195,.13,-.215,-.02),[quad(-.180,-.150,-.205,-.03),quad(-.138,.075,-.205,-.03),quad(.088,.115,-.205,-.03)])
face=Point(-.03,-.155); dots=[Point(-.03+.082*math.cos(a),-.155+.082*math.sin(a)).buffer(.0095) for a in np.arange(12)*math.pi/6]
item(face.buffer(.108),[*dots,line([(-.035,-.165),(.03,-.13)],.017,False),line([(-.035,-.165),(-.065,-.125)],.012,False),face.buffer(.014)])
eave=Polygon([(-.265,.02),(-.20,.05),(.155,.012),(.215,-.02),(.248,-.055),(.24,-.075),(-.255,-.012)]); items.append((eave,eave.difference(U([line([(-.25,.005),(.235,-.058)],.006,False)])),None))
roof=Polygon([(-.20,.052),(-.14,.075),(.025,.33),(.07,.335),(.13,.09),(.155,.014)]); cuts=[]
for k in range(7):
    y=.062+.041*k; cuts.append(line([(-.3,y+.032),(.3,y-.032)],.0075,False))
items.append((roof,roof.difference(U(cuts)),None))
item(Polygon(smooth([(.027,.335),(.03,.36),(.05,.40),(.068,.37),(.072,.34)],4))); spire=Polygon([(.052,.395),(.075,.50),(.087,.585),(.095,.50),(.075,.385)]); items.append((spire,spire,None))
# --- what is hidden by later layers goes; then everything merges by height
low,high,tint,above=[],[],{'Rust':[],'Deep':[]},Polygon()
for sil,ridge,t in reversed(items):
    sil=sil.intersection(field); low.append(sil); high.append(ridge.intersection(field).difference(above))
    if t:
        parts=[sil.difference(ridge)] if isinstance(t,str) else t[1]; key=t if isinstance(t,str) else t[0]
        tint[key]+=[p.difference(ridge).difference(above) for p in parts]
    above=U([above,sil])
def rings(g,least=2e-5):
    g=g.buffer(.0008).buffer(-.0016).buffer(.0008).simplify(.0011); gs=g.geoms if hasattr(g,'geoms') else [g]; o=[]
    for p in gs:
        if p.geom_type=='Polygon' and p.area>least: o.append([list(map(list,p.exterior.coords[:-1])),*[list(map(list,h.coords[:-1])) for h in p.interiors if Polygon(h).area>8e-6]])
    return o
def r5(x): return round(float(x),4)
def solid(rs):
    """Points, outline edges and triangles of polygons, ready to be raised."""
    import shapely
    v,e,f=[],[],[]
    for poly in rs:
        ix={}; g=Polygon(poly[0],poly[1:]).buffer(0)
        for q in (g.geoms if hasattr(g,'geoms') else [g]):
            q=shapely.geometry.polygon.orient(q)
            for ring in (q.exterior,*q.interiors):
                c=list(ring.coords)[:-1]; n=[]
                for p in c:
                    if p not in ix: ix[p]=len(v); v.append([r5(p[0]),r5(p[1])])
                    n.append(ix[p])
                e+=[[n[k],n[(k+1)%len(n)]] for k in range(len(n))]
            for t in shapely.constrained_delaunay_triangles(q).geoms:
                f.append([ix[p] for p in list(shapely.geometry.polygon.orient(t).exterior.coords)[:3]])
    return [v,e,f]
# --- paving round the plate
# Hexagonal slabs, straight sided: the corners of each as they stand in the 1280 by 717 picture.
SLABS="""975,360 1085,398 1103,462 1085,500 1010,528 885,485 862,450 868,425 930,385
980,275 1060,262 1170,312 1188,355 1170,385 1105,396 985,350 975,315
1065,195 1095,182 1200,188 1248,222 1250,250 1195,288 1085,262 1062,232
945,125 965,108 1060,102 1115,130 1125,160 1080,188 985,170 950,145
1020,65 1060,50 1150,62 1180,95 1165,118 1110,122 1025,92
850,55 880,42 950,38 1005,62 1008,88 975,108 900,98 855,75
940,165 1010,185 1050,215 1052,245 1010,268 980,270 972,225
832,88 880,92 930,118 935,150 925,157 885,120
925,12 935,-8 1060,-8 1070,38 1040,54 985,48 930,30
770,-8 910,-8 915,22 880,38 835,42 772,22
675,40 700,30 775,25 830,45 833,72 805,85 760,72 678,60
508,38 560,20 630,22 660,38 660,52 640,55 570,52 508,52
612,-8 755,-8 750,18 715,28 680,32 625,22
455,-8 600,-8 598,15 560,20 520,30 470,22 452,12
365,42 440,22 495,30 500,48 470,62 345,80 340,70
350,20 390,-4 440,-4 445,12 380,35 352,35
200,70 235,38 310,22 342,42 345,60 320,82 225,95 195,88
240,105 290,85 355,80 360,92 225,138 218,130
70,125 95,98 205,88 225,102 222,125 180,150 90,165 62,150
78,195 100,172 165,155 178,162 130,205 110,240 95,243 70,222
-20,250 60,232 100,250 102,275 70,315 -20,332
-20,338 60,325 88,345 105,400 92,425 35,440 -20,440
-20,105 40,97 80,105 80,125 55,150 -20,170
-20,180 60,170 72,182 62,215 20,238 -20,240
205,492 260,502 420,535 408,590 385,612 255,648 232,645 165,598 170,560
445,538 560,530 680,512 700,525 702,605 690,628 570,672 530,675 432,622 432,570
735,540 760,515 895,503 970,535 998,580 1000,640 980,665 880,700 830,695 740,640 725,600
1010,560 1040,535 1110,512 1160,515 1275,565 1290,640 1230,700 1080,690 1015,640
1118,420 1140,395 1200,382 1295,415 1295,500 1200,517 1130,490 1115,460
1195,305 1225,285 1300,280 1300,385 1250,380 1200,345
1255,215 1300,205 1300,276 1265,270
1128,140 1150,122 1210,120 1300,150 1300,198 1255,205 1200,180 1135,165
1085,25 1110,10 1190,15 1210,45 1205,70 1155,60 1095,45
1185,85 1215,65 1300,75 1300,140 1215,113 1190,105
1085,-8 1300,-8 1300,65 1215,55 1205,10 1110,3
705,502 735,490 845,455 850,462 838,478 770,500
790,505 850,492 880,498 872,512 840,520 795,515
-20,480 60,450 110,450 165,482 172,510 140,585 100,598 -20,560
-20,580 95,612 200,645 218,690 215,760 -20,760
230,685 310,652 395,632 450,650 515,715 520,760 230,760
545,760 555,705 700,655 720,660 800,715 800,760
830,760 870,722 1000,690 1060,712 1060,760
1080,760 1090,712 1240,718 1300,670 1300,760
-20,60 90,35 180,25 190,45 110,85 -20,92
-20,48 -20,-8 180,-8 170,15 90,27
200,-8 340,-8 335,10 240,28 200,30"""
C=json.loads((Path(__file__).parent/'data/manhole.json').read_text())
def down(x,y):
    """The point of the ground under that pixel."""
    f=C['lens']/36*1280; c=np.array(C['cam']); sx,sy=C['shift']
    d=np.array(C['rot'])@np.array([(x-640+sx*1280)/f,(y-358.5-sy*1280)/f,1]); return tuple((c+d*(-c[2]/d[2]))[:2])
hole=Point(0,0).buffer(1.085,quad_segs=64); stones=[]
for i,row in enumerate(SLABS.split('\n')):
    p=Polygon([down(*map(float,q.split(','))) for q in row.split()]).buffer(0).difference(hole).buffer(-.012).buffer(.012)
    for s in (p.geoms if hasattr(p,'geoms') else [p]):
        if s.area>.002:
            e=[(x+.0022*math.sin(31*y+i),y+.0022*math.sin(27*x+2*i)) for x,y in s.segmentize(.03).exterior.coords]; stones.append(rings(Polygon(e).buffer(0),.002))
ring=lambda a,b:Point(0,0).buffer(b,quad_segs=64).difference(Point(0,0).buffer(a,quad_segs=64))
dents=[A.rotate(A.scale(Point(.925*math.cos(a),.925*math.sin(a)).buffer(1),.026,.021),25) for a in np.radians([22,31,40,49,200,209,218,227])]
J=json.loads(json.dumps(dict(low=rings(U(low)),high=rings(U(high)),rust=rings(U(tint['Rust'])),deep=rings(U(tint['Deep'])),band=rings(ring(.852,1.0).difference(U(dents))),lip=rings(ring(.838,.852)),edge=rings(ring(1.0,1.012)),outer=rings(ring(1.012,1.07)),stones=stones)))
T={k:[solid([p]) for p in v] if k!='stones' else [solid(p) for p in v if p] for k,v in J.items()}
out=Path(__file__).parent/'data/manhole_outline.json'; out.write_text(json.dumps(T,separators=(',',':'))); print({k:len(v) for k,v in T.items()})

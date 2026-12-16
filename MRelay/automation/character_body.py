# SPDX-License-Identifier: GPL-3.0-only
"""Parametric chibi dress and body. All coordinates use the avatar rest frame."""
from math import sin, cos, tau
import bpy
import bmesh


def build_body(ctx, collection, palette):
    objects = []
    colors = dict(palette, pearl='#E0DEEC', lace='#FFFDF7', blue='#476297',
                  gold='#F1C183', warm='#F2C8BD', midnight='#101425', silk='#253258')
    mats = {}

    def material(key):
        if key not in mats:
            raw = bytes.fromhex(colors[key].lstrip('#'))
            srgb = [c/255 for c in raw[:3]]
            rgba = tuple(c/12.92 if c <= .04045 else ((c+.055)/1.055)**2.4 for c in srgb) + (1.,)
            m = bpy.data.materials.new('Dress | ' + key)
            m.diffuse_color = rgba
            m.use_nodes = True
            node = m.node_tree.nodes.get('Principled BSDF')
            node.inputs['Base Color'].default_value = rgba
            node.inputs['Roughness'].default_value = .48 if key=='gold' else .79
            node.inputs['Specular IOR Level'].default_value = .18
            mats[key] = m
        return mats[key]

    def create(name, part, verts, faces, shades, smooth=True):
        data = bpy.data.meshes.new(name)
        data.from_pydata(verts, [], faces)
        keys = list(dict.fromkeys(shades))
        for key in keys:
            data.materials.append(material(key))
        for f, key in zip(data.polygons, shades, strict=True):
            f.material_index = keys.index(key)
            f.use_smooth = smooth
        bm = bmesh.new()
        try:
            bm.from_mesh(data)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            bm.to_mesh(data)
        finally:
            bm.free()
        data.update()
        obj = bpy.data.objects.new(name, data)
        obj['part'] = part
        collection.objects.link(obj)
        objects.append(obj)

    def loft(name, part, rings, bands, smooth=True):
        # Consecutive closed contours, with the same winding and vertex count.
        n = len(rings[0])
        verts = [v for ring in rings for v in ring]
        faces = [tuple(reversed(range(n)))]
        shades = [bands[0]]
        for i, key in enumerate(bands):
            for j in range(n):
                a, b = i*n+j, i*n+(j+1)%n
                faces.append((a, b, b+n, a+n))
                shades.append(key)
        faces.append(tuple(range(len(verts)-n, len(verts))))
        shades.append(bands[-1])
        create(name, part, verts, faces, shades, smooth)

    def lathe(name, part, rows, bands, count=12):
        rings = []
        for x, y, z, w, d in rows:
            rings.append([(x+w*sin(tau*j/count), y-d*cos(tau*j/count), z) for j in range(count)])
        loft(name, part, rings, bands)

    def bead(name, part, x, y, z, w, d, h, key, n=8):
        lathe(name, part, [(x,y,z+h*t,w*r,d*r)
              for t,r in ((-.92,.39),(-.42,.91),(.42,.91),(.92,.39))], [key]*3,n)

    def badge(name, part, points, y, key, depth=.024):
        # Low-relief ornaments with their own walls and a faceted face.
        rings = [[(x, y+dy, z) for x,z in points] for dy in (depth,0)]
        loft(name, part, rings, [key], False)

    # Continuous overskirt with woven trim, scalloped petticoat and radial pleats.
    rows = [(.304,.664,.45),(.332,.732,.50),(.385,.747,.515),
            (.398,.748,.515),(.424,.727,.52),(.476,.708,.509),
            (.491,.696,.502),(.552,.669,.48),(.571,.658,.478),
            (.714,.579,.424),(.86,.40,.323),(.932,.312,.258)]
    rings = []
    for z,w,d in rows:
        ring = []
        for j in range(48):
            a = tau*j/48
            wave = cos(12*a)
            amount = (1.-z)*.054
            if z>.55:
                amount *= min(1.,max(0.,(abs(sin(a))-.62)*4))
            ring.append(((w+amount*wave)*sin(a), -(d+amount*wave)*cos(a),
                         z-amount*.24*wave))
        rings.append(ring)
    loft('Midnight | Pleated skirt','skirt',rings,
         ['pearl','white','pearl','midnight','ink','blue','ink','pearl','silk','silk','ink'])

    # Apron and lace are a shallow closed shell following the skirt, not a plane.
    def drape(x,z):
        # Interpolate the actual skirt rows so the embroidery follows the cloth.
        for (h,w,d),(h2,w2,d2) in zip(rows,rows[1:]):
            if z<=h2:
                t=(z-h)/(h2-h)
                width=w+(w2-w)*t
                depth=d+(d2-d)*t
                return depth*max(.01,1-(x/width)**2)**.5
        return rows[-1][2]*max(.01,1-(x/rows[-1][1])**2)**.5

    levels = [(.605,.401),(.674,.394),(.705,.394),
              (.749,.394),(.85,.408),(.934,.324)]
    grid = []
    for i,(z,w) in enumerate(levels):
        line = []
        for j in range(25):
            u = j/12-1
            r = u*.91
            scallop = .014*cos(j*tau/4) if i==0 else 0.
            x=w*sin(r)
            height=z+.114*u*u*(1-i/5)-scallop
            line.append((x,-drape(x,height)-.022,height))
        grid.append(line)
    verts = [v for row in grid for v in row]
    n = len(verts)
    verts += [(x,y+.049,z) for x,y,z in verts]
    faces, shades = [],[]
    for i in range(len(grid)-1):
        for j in range(24):
            a = i*25+j
            q = (a,a+1,a+26,a+25)
            faces.extend([q,tuple(k+n for k in reversed(q))])
            shades.extend([('lace','pearl','white','white','white')[i] if 0<j<23 else 'pearl','pearl'])
    rim = list(range(25))+[i*25+24 for i in range(1,6)]+list(range(n-2,n-26,-1))+[i*25 for i in range(4,0,-1)]
    for a,b in zip(rim,rim[1:]+rim[:1]):
        faces.append((a,b,b+n,a+n))
        shades.append('pearl')
    create('Porcelain | Scalloped apron','skirt',verts,faces,shades)

    lathe('Bodice | Empire waist','torso',
          [(0,0,z,x,y) for z,x,y in ((.87,.34,.28),(.924,.34,.281),(.94,.342,.282),
           (1.0,.326,.278),(1.045,.309,.265),(1.21,.36,.284),(1.33,.338,.241),
           (1.393,.195,.174),(1.53,.14,.134))],
          ['ink','blue','white','pearl','ink','silk','white','skin'],16)
    badge('Bib | Ivory','torso',[(-.153,1.343),(.153,1.343),(.1,1.033),(-.1,1.033)],-.29,'white',.13)
    for sign,side in ((1,'L'),(-1,'R')):
        arm,leg = 'arm.'+side,'leg.'+side
        def side_loft(label, part, rows, bands, count=10):
            lathe(label+'.'+side,part,[(sign*(x-.069 if part==leg else x),y,z,w,d) for x,y,z,w,d in rows],bands,count)

        side_loft('Stocking',leg,[(.221,0,.11,.094,.097),(.221,0,.238,.099,.111),
                  (.21,.004,.253,.1,.111),(.207,.013,.3,.096,.11),(.184,.036,.47,.114,.127)],
                  ['white','pearl','white','pearl'])
        side_loft('Mary Jane',leg,[(.22,-.067,0,.125,.176),(.22,-.067,.032,.142,.195),
                  (.22,-.073,.066,.144,.2),(.22,-.075,.135,.136,.19),(.22,-.041,.188,.107,.134)],
                  ['midnight','midnight','ink','silk'],12)
        bead('Buckle.'+side,leg,sign*.15,-.196,.169,.086,.018,.021,'pearl',6)

        # The cuff shares its boundary with the sleeve to avoid intersecting trims.
        side_loft('Puff sleeve',arm,[(.523,-.168,.829,.137,.146),(.519,-.162,.851,.139,.146),
                  (.503,-.111,.894,.12,.139),(.502,-.105,.9,.122,.14),
                  (.502,-.101,.904,.15,.158),(.484,-.089,.94,.15,.158),
                  (.457,-.063,.978,.146,.158),(.45,-.056,.99,.146,.158),
                  (.399,-.032,1.201,.154,.18),(.362,-.019,1.302,.14,.17),
                  (.326,0,1.368,.086,.105)],
                  ['pearl','white','pearl','ink','ink','silk','blue','ink','silk','ink'],12)
        bead('Hand.'+side,arm,sign*.536,-.199,.78,.096,.106,.116,'skin',10)
        bead('Thumb.'+side,arm,sign*.47,-.264,.797,.05,.043,.054,'skin',6)

        # Tapered leaf ear and warm inner cartilage, hidden at the root by side locks.
        contours = []
        for x,y,z,d,h in ((.63,-.441,1.827,.068,.082),(.743,-.49,1.821,.078,.111),
                          (.882,-.513,1.832,.063,.078),(1.126,-.525,1.905,.006,.008)):
            contours.append([(sign*x,y-d*cos(j*tau/10),z+h*sin(j*tau/10)) for j in range(10)])
        loft('Leaf ear.'+side,'head',contours,['skin','skin','skin'])
        badge('Ear lining.'+side,'head',[(sign*x,z) for x,z in
              ((.761,1.773),(.758,1.863),(.838,1.876),(1.035,1.887),(.86,1.806))],
              -.578,'warm',.045)

        for i in range(4):
            bead('Lace.'+side,'torso',sign*(.181+.03*i),-.255+i*.018,1.065+i*.077,
                 .057,.084,.066,'white',7)
        badge('Ribbon.'+side,'torso',[(sign*x,z) for x,z in
              ((.004,1.239),(.152,1.326),(.189,1.308),(.182,1.175),(.155,1.17),(.004,1.211))],
              -.338,'ink',.125)
        badge('Ribbon tail.'+side,'torso',[(sign*x,z) for x,z in
              ((.012,1.22),(.064,1.235),(.144,1.058),(.077,1.088),(.044,1.054))],
              -.316,'silk',.097)
        badge('Back bow.'+side,'torso',[(sign*x,z) for x,z in
              ((.018,.99),(.268,1.096),(.322,1.046),(.304,.807),(.253,.774),(.018,.914))],
              .225,'white',.17)
        points=[(.018,.972),(.123,.956),(.358,.597),(.267,.584),(.119,.518)]
        rings=[[(sign*x,drape(x,z)+dy,z) for x,z in points] for dy in (-.039,.044)]
        loft('Sash tail.'+side,'skirt',rings,['white'],False)
        for i in range(3):
            x,z=[(.079,.72),(.1,.77),(.046,.68)][i]
            points=[(sign*(x+u),z+v) for u,v in [(-.021,0),(.005,.026),(.04,.036),(.031,-.003),(.009,-.014)]]
            rings=[[(x,-drape(x,z)-.041+dy,z) for x,z in points] for dy in (.037,0)]
            loft('Petal.'+side,'skirt',rings,['blue'],False)
    bead('Back knot','torso',0,.389,.947,.083,.064,.079,'pearl')

    bead('Bow knot','torso',0,-.339,1.237,.064,.036,.06,'blue')
    badge('Cross horizontal','torso',[(-.031,1.229),(.031,1.229),(.031,1.245),(-.031,1.245)],-.38,'white')
    badge('Cross vertical','torso',[(-.008,1.202),(.008,1.202),(.008,1.272),(-.008,1.272)],-.382,'white')
    # A small outlined star medallion on the apron.
    for i,(radius,key) in enumerate(((.084,'blue'),(.057,'light'),(.031,'iris'))):
        xy=[]
        for j in range(10):
            a=tau*j/10
            r=radius*(.77 if j%2 else 1.)
            xy.append((sin(a)*r,.764+cos(a)*r))
        # Follow the apron slope.
        rings=[[(x,-drape(x,z)-.045-.009*i+dy,z) for x,z in xy] for dy in (.032,0)]
        loft('Apron emblem','skirt',rings,[key],False)
    return objects

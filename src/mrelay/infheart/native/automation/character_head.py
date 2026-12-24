# SPDX-License-Identifier: GPL-3.0-only
"""Editable low-poly doll head. Coordinates are in the character's local frame."""
from math import cos, sin, pi, sqrt
from mathutils import Vector
from mathutils.bvhtree import BVHTree
import bpy
import bmesh


def build_head(ctx, collection, palette):
    objects = []
    materials = {}
    colors = dict(palette, blush='#EA928E', glint='#D7EEFF', ocean='#89C4F5',
                  lining='#C9C8DF', sparkle='#FFFFFF', velvet='#294064', ribbon='#354F88',
                  core='#273984', vivid='#486BCA', sky='#69A5F2', ice='#BBEBFF',
                  lips='#9C4A5A', brow='#A35E56')

    def material(key):
        if key in materials:
            return materials[key]
        rgb = bytes.fromhex(colors[key].lstrip('#'))
        rgba = tuple(x / 3294.6 if x <= 10 else ((x / 255 + .055) / 1.055)**2.4 for x in rgb) + (1.,)
        m = bpy.data.materials.new('Doll · ' + key)
        m.diffuse_color = rgba
        if m.node_tree is None:
            m.use_nodes = True
        shader = m.node_tree.nodes.get('Principled BSDF')
        shader.inputs['Base Color'].default_value = rgba
        shader.inputs['Roughness'].default_value = .73
        shader.inputs['Specular IOR Level'].default_value = .14
        if key in {'sparkle', 'glint', 'ocean', 'ice'}:
            shader.inputs['Emission Color'].default_value = rgba
            shader.inputs['Emission Strength'].default_value = .38
        materials[key] = m
        return m

    def shell(name, part, rings, color):
        n = len(rings[0])
        verts = [tuple(v) for ring in rings for v in ring]
        faces = []
        for i in range(len(rings) - 1):
            for j in range(n):
                a = n*i+j
                b = n*i+(j+1)%n
                faces.append((a, b, b+n, a+n))
        # Triangular fans keep even non-planar end caps predictable.
        for offset, sign in [(0, -1), (len(verts)-n, 1)]:
            mid = len(verts)
            verts.append(tuple(sum((Vector(v) for v in verts[offset:offset+n]), Vector())/n))
            for j in range(n):
                faces.append((mid, offset+j, offset+(j+sign)%n))
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        mesh.materials.append(material(color))
        for p in mesh.polygons:
            p.use_smooth = True
        # Narrow, irregular bands on the hidden side of each lock create a
        # readable silhouette without an outline pass or baked lighting.
        if name in {'Temple','Face curl','Bangs','Inner fringe','Center fringe',
                    'Wave','Back wave','Lower curl'}:
            mesh.materials.append(material('shade'))
            mesh.materials.append(material('ribbon'))
            for i,p in enumerate(mesh.polygons):
                u=(i % n + .5)*2*pi/n
                if i >= (len(rings)-1)*n:
                    continue
                if abs(cos(u))>.89 or sin(u)>.76:
                    p.material_index=1
                elif -.88>sin(u) and i//n > 2:
                    p.material_index=2
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            if bm.calc_volume(signed=True) < 0:
                bm.faces.ensure_lookup_table()
                bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
                bm.to_mesh(mesh)
        finally:
            bm.free()
        mesh.update()
        if part.startswith('eye.') and name not in {'Upper lash','Outer lash'}:
            normals = [(v.co.x*.92, -1., (v.co.z-1.94)*.91) for v in mesh.vertices]
            mesh.normals_split_custom_set_from_vertices([Vector(v).normalized() for v in normals])
        obj = bpy.data.objects.new(name, mesh)
        obj['part'] = part
        collection.objects.link(obj)
        objects.append(obj)
        return obj

    def angles(n):
        return [2*pi*i/n for i in range(n)]

    def oval(name, part, center, radii, color, n=10, sections=4, tilt=0.):
        x,y,z = center
        a,b,c = radii
        rings = []
        for j in range(1,sections+1):
            v = pi*j/(sections+1)
            ring = []
            for u in angles(n):
                h,t = a*sin(v)*cos(u), c*cos(v)
                ring.append((x+h*cos(tilt)-t*sin(tilt), y+b*sin(v)*sin(u), z+h*sin(tilt)+t*cos(tilt)))
            rings.append(ring)
        return shell(name,part,rings,color)

    def strand(name, path, color, n=7, part='hair'):
        # Each path point specifies x, y, z, half-width and half-depth.
        if name in {'Wave','Lower curl','Face curl'}:
            # Centred subdivision keeps the point of each tapered lock.
            controls=[path[0],*path,path[-1]]
            smooth=[]
            for i,point in enumerate(path[:-1]):
                smooth.append(point)
                if i==0 or i==len(path)-2:continue
                smooth.append(tuple((9*(b+c)-a-d)/16 for a,b,c,d in zip(*controls[i:i+4])))
            path=[*smooth,path[-1]]
        rings=[]
        for i,(x,y,z,w,d) in enumerate(path):
            a,b = path[max(0,i-1)],path[min(i+1,len(path)-1)]
            tangent = Vector((b[0]-a[0], b[2]-a[2])).normalized()
            rings.append([(x+w*cos(t)*tangent.y,y+d*sin(t),z-w*cos(t)*tangent.x) for t in angles(n)])
        return shell(name,part,rings,color)

    # Soft cheeks with a short, rounded jaw.
    levels = [(1.405,.16,.18),(1.45,.39,.39),(1.535,.60,.53),(1.68,.74,.625),
              (1.88,.807,.669),(2.09,.823,.676),(2.31,.785,.63),(2.5,.68,.54),
              (2.68,.50,.38),(2.785,.24,.20)]
    face = shell('Face','head',[[(a*cos(t),b*sin(t),z) for t in angles(24)]
                         for z,a,b in levels], 'skin')

    def surface(mesh):
        return BVHTree.FromPolygons([v.co for v in mesh.vertices],
                                    [p.vertices[:] for p in mesh.polygons])

    skin = surface(face.data)

    def front(x,z):
        hit = skin.ray_cast((x,-2,z),(0,1,0))[0]
        if hit is None:
            raise ValueError('Facial detail outside the face')
        return hit.y

    def mark(name, part, x,z,w,h,depth,color,n=12,angle=0.):
        rings=[]
        for f,offset in [(.97,depth*.195-.009),(1.,depth*.195)]:
            ring=[]
            for t in angles(n):
                a=x+f*(w*cos(t)*cos(angle)-h*sin(t)*sin(angle))
                b=z+f*(w*cos(t)*sin(angle)+h*sin(t)*cos(angle))
                ring.append((a,front(a,b)-offset,b))
            rings.append(ring)
        return shell(name,part,rings,color)

    for s in [-1,1]:
        eye='eye.L' if s>0 else 'eye.R'
        x=.288*s
        mark('Sclera',eye,x,1.899,.196,.169,.028,'white',20)
        mark('Iris rim',eye,x,1.902,.148,.167,.052,'ink',20)
        mark('Iris twilight',eye,x,1.898,.131,.151,.074,'core',18)
        mark('Iris blue',eye,x,1.865,.123,.112,.094,'vivid',16)
        mark('Iris sky',eye,x,1.837,.111,.086,.113,'sky',14)
        mark('Iris pool',eye,x,1.801,.076,.046,.131,'ice',14)
        mark('Pupil',eye,x,1.942,.056,.096,.15,'ink',14)
        mark('Catchlight',eye,x-.046,1.989,.034,.046,.181,'sparkle',12,-.12)
        mark('Reflex',eye,x+.062,1.857,.014,.017,.173,'glint',8)
        mark('Reflex dot',eye,x+.086,1.882,.007,.009,.169,'sparkle',6)
        def trace(coords):
            return [(s*u,front(s*u,v)-d*.22,v,r,r*.7) for u,v,r,d in coords]
        strand('Upper lash',trace([(.089,1.94,.004,.08),(.126,2.008,.014,.094),
                (.187,2.052,.023,.114),(.259,2.073,.026,.117),(.329,2.073,.031,.12),
                (.39,2.052,.036,.117),(.449,2.009,.032,.116),(.493,1.955,.028,.10),
                (.539,1.96,.004,.09)]),'ink',7,eye)
        strand('Outer lash',trace([(.414,2.031,.024,.10),(.475,1.95,.025,.11),
                (.48,1.884,.013,.10),(.458,1.827,.004,.085)]),'ink',6,eye)
        strand('Eyeliner',trace([(.404,2.029,.015,.11),(.484,2.051,.003,.12)]),'ink',5,eye)
        strand('Brow',trace([(.154,2.15,.003,.042),(.238,2.193,.011,.042),
               (.321,2.204,.012,.042),(.416,2.172,.003,.042)]),'brow',6,'head')
        mark('Cheek','head',.471*s,1.752,.092,.027,.025,'blush',10)
        for j in range(2):
            mark('Cheek fleck','head',s*(.445+.046*j),1.756,.007,.022,.043,'white',5,-.46)
    strand('Smile',[(x,front(x,z)-.006,z,r,r) for x,z,r in
           [(-.071,1.657,.004),(-.043,1.64,.009),(0,1.633,.009),(.043,1.64,.009),(.071,1.657,.004)]],
           'lips',6,'head')

    # Scalp hem rises at the front to keep the eyes clear.
    cap=[]
    for i in range(1,11):
        ring=[]
        for u in angles(24):
            v=(2.49-1.42*max(0,-sin(u))**1.56)*i/10
            ring.append((.91*sin(v)*cos(u),.055+.795*sin(v)*sin(u),2.105+.834*cos(v)))
        cap.append(ring)
    shell('Crown','hair',cap,'hair')
    oval('Back mantle','hair',(0,.39,1.634),(.812,.427,.50),'shade',14,7)

    for s in [-1,1]:
        def mirror(path):
            return [(s*x,y,z,w,d) for x,y,z,w,d in path]

        oval('Underlock','hair',(.70*s,-.19,1.996),(.174,.342,.54),'shade',7,4)
        for j in range(3):
            lift=[.82,.706,.055][j]
            x=.16+j*.273
            strand('Back wave',mirror([(x*.64,.43,2.54,.14,.145),(x*.94,.61-.087*j,2.32,.213,.20),
                (x,.721-.096*j,2.05,.218,.21),(x+.074,.73-.1*j,1.47+.43*lift,.207,.18),
                (x+.108,.663-.099*j,1.08+.68*lift,.18,.183),(x+.15,.57-.105*j,.76+.84*lift,.161,.165),
                (x+.028,.535-.12*j,.49+lift,.103,.10),(x-.099,.50-.138*j,.48+lift,.012,.016)]),
                'hair',7)
        strand('Wave',mirror([(.405,.09,2.62,.214,.22),(.695,.05,2.315,.235,.34),
                (.754,.02,1.949,.212,.333),(.772,.016,1.564,.17,.27),
                (.912,.011,1.244,.163,.247),(.988,.005,1.036,.13,.191),
                (.923,-.06,.872,.113,.128),(.721,-.116,.802,.012,.031)]),'hair',9)
        strand('Lower curl',mirror([(.66,-.222,1.797,.149,.163),(.696,-.222,1.549,.148,.164),
                (.831,-.228,1.248,.131,.133),(.822,-.251,1.05,.142,.111),
                (.742,-.267,.809,.106,.112),(.827,-.294,.668,.085,.071),(.933,-.258,.675,.057,.07),
                (.99,-.21,.744,.009,.016)]),'hair',8)
        strand('Outer flick',mirror([(.774,.09,1.743,.062,.091),(.834,-.06,1.515,.069,.084),
                (1.006,-.09,1.316,.052,.062),(1.075,-.12,1.192,.04,.05),
                (1.066,-.132,1.071,.034,.043),(.921,-.19,.971,.02,.027)]),'shade',7)
        strand('Temple',mirror([(.38,-.375,2.747,.111,.119),(.56,-.438,2.573,.187,.181),
                (.7,-.39,2.332,.182,.149),(.77,-.354,2.143,.143,.13),
                (.856,-.372,1.971,.116,.118),(1.052,-.373,1.90,.009,.012)]),'hair',8)
        strand('Face curl',mirror([(.527,-.48,2.49,.108,.131),(.6,-.52,2.254,.153,.142),
                (.648,-.516,2.029,.106,.132),(.609,-.501,1.799,.093,.115),
                (.532,-.491,1.636,.073,.09),(.593,-.456,1.491,.063,.072),
                (.738,-.443,1.46,.009,.015)]),'hair',8)
        strand('Bangs',mirror([(.091,-.306,2.851,.096,.079),(.203,-.527,2.696,.183,.147),
                (.303,-.63,2.535,.17,.136),(.379,-.69,2.397,.132,.135),
                (.485,-.64,2.285,.086,.089),(.577,-.58,2.15,.009,.011)]),'hair',8)
        strand('Inner fringe',mirror([(.037,-.432,2.785,.079,.091),(.09,-.644,2.573,.173,.153),
                (.121,-.725,2.391,.152,.126),(.121,-.724,2.269,.103,.102),
                (.097,-.704,2.115,.044,.067),(.132,-.686,2.026,.006,.012)]),'hair',8)
        strand('Silk',mirror([(.825,-.353,1.29,.003,.004),(.847,-.349,1.112,.018,.012),
                (.816,-.344,.964,.016,.011),(.774,-.351,.861,.004,.003)]),'light',5)
        oval('Crown gleam','hair',(s*.098,-.883,2.491),(.035,.008,.052),'light',6,3,s*.26)
        for j in range(2):
            oval('Gleam','hair',(s*(.283+.073*j),-.816+.014*j,2.482-.029*j),
                 (.041-.012*j,.009,.069-.022*j),'light',6,3,s*.26)
    strand('Center fringe',[(.072,-.52,2.729,.072,.127),(-.025,-.662,2.564,.155,.133),
            (-.051,-.753,2.374,.134,.117),(-.051,-.749,2.235,.136,.107),
            (-.011,-.72,2.078,.074,.062),(.07,-.687,1.967,.006,.01)],'hair',8)
    # A small highlight must sink into the visible fringe even in profile.
    fringe = [surface(o.data) for o in objects if o.name.startswith(('Bangs','Inner fringe','Center fringe'))]
    for o in objects:
        if o.name.startswith(('Gleam','Crown gleam')):
            vs = o.data.vertices
            center = sum((v.co for v in vs), Vector()) / len(vs)
            hits = [tree.ray_cast((center.x,-2,center.z),(0,1,0))[0] for tree in fringe]
            nearest = min((h for h in hits if h is not None),key=lambda h:h.y)
            for v in vs:
                v.co.y = nearest.y + (v.co.y-center.y)*1.9
            o.data.update()
    # The ribbon is anchored over the dome, not painted onto a flat card.
    def arch(t, r):
        return (r*sin(t),-.077,2.111+.916*r*cos(t))
    # One gathered ruffle with a continuous arched hem and nine scallops.
    def lace_ring(t,lift):
        ring=[]
        for r,y in [(.902,-.134),(.974+lift,-.13-lift*.35),(1.005+lift,-.062),
                    (.988+lift,.035),(.93,.037),(.894,-.032)]:
            x,_,z=arch(t,r)
            ring.append((x,y-.051,z))
        return ring
    ruffle=[lace_ring((i/54-.5)*2.594,.104*sin(pi*(i%6)/6)**.63) for i in range(55)]
    shell('Lace','hair',ruffle,'white')
    strand('Headband',[(*arch(-1.322+2.644*i/24,.908),.039,.143) for i in range(25)],'shade',6)
    strand('Loop',[(.036,-.066,2.943,.048,.048),(-.007,-.089,3.118,.053,.052),
            (-.084,-.116,3.209,.057,.056),(-.189,-.136,3.26,.058,.054),
            (-.312,-.142,3.272,.055,.052),(-.421,-.156,3.238,.052,.05),
            (-.502,-.167,3.168,.049,.049),(-.538,-.169,3.09,.044,.044),
            (-.535,-.17,3.017,.04,.044),(-.489,-.194,2.977,.034,.042),
            (-.409,-.202,2.972,.023,.024),(-.328,-.209,3.005,.01,.011)],'shade',7)
    return objects


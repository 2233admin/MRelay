# SPDX-License-Identifier: GPL-3.0-only
"""Portable inserts contain values and pixels, never external paths, arbitrary nodes or scripts."""
import array
import base64
import math
import sys
import bpy
from .hard_surface import require


MAX_PIXELS = 4194304
CHANNELS = {'Base Color', 'Metallic', 'Roughness', 'Alpha', 'IOR', 'Emission Color',
            'Emission Strength', 'Specular IOR Level', 'Coat Weight', 'Coat Roughness',
            'Transmission Weight', 'Subsurface Weight', 'Normal'}


def _floats(value,n):
    require(isinstance(value,(list,tuple)) and len(value)==n and all(
            type(v) in (float,int) and math.isfinite(v) and abs(v)<1e10 for v in value),'Invalid numeric value')
    return value


def _pixels(image,store):
    if image.name in store:
        return image.name
    require(image.source in {'FILE','GENERATED'} and
            not image.is_multiview,'Only still images supported')
    width,height=image.size
    count=width*height
    require(0<count<=MAX_PIXELS-sum(i['width']*i['height'] for i in store.values())
            and len(image.pixels)==count*4,'Image budget exceeded or missing RGBA')
    pixels=array.array('f',[0])*len(image.pixels)
    image.pixels.foreach_get(pixels)
    if sys.byteorder!='little':
        pixels.byteswap()
    store[image.name]=dict(width=width,height=height,rgba=base64.b64encode(pixels).decode('ascii'),
                           colorspace=image.colorspace_settings.name,alpha=image.alpha_mode)
    return image.name


def _mat(mat,images):
    data=dict(name=mat.name,color=list(mat.diffuse_color),metallic=mat.metallic,roughness=mat.roughness,
              nodes=bool(mat.use_nodes),inputs={})
    if not mat.use_nodes:
        return data
    tree=mat.node_tree
    outputs=[n for n in tree.nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output]
    require(len(outputs)==1 and outputs[0].inputs['Surface'].is_linked and
            not any(s.is_linked for s in outputs[0].inputs if s.name!='Surface'),'Unsupported material output')
    shader=outputs[0].inputs['Surface'].links[0].from_node
    require(shader.type=='BSDF_PRINCIPLED','Only direct Principled BSDF supported')
    for socket in shader.inputs:
        name=socket.name
        if name not in CHANNELS:
            require(not socket.is_linked,'Unsupported link '+name)
            continue
        if not socket.is_linked:
            if name!='Normal':
                val=socket.default_value
                data['inputs'][name]=list(val) if hasattr(val,'__len__') else val
            continue
        link=socket.links[0]
        item={}
        if name=='Normal':
            normal=link.from_node
            require(normal.type=='NORMAL_MAP' and normal.space=='TANGENT' and normal.inputs['Color'].is_linked
                    and not normal.inputs['Strength'].is_linked,'Expected tangent space normal map')
            item.update(strength=normal.inputs['Strength'].default_value,uv=normal.uv_map)
            link=normal.inputs['Color'].links[0]
        tex=link.from_node
        require(tex.type=='TEX_IMAGE' and tex.image and not tex.inputs['Vector'].is_linked
                and tex.projection=='FLAT','Only UV image inputs supported')
        item.update(image=_pixels(tex.image,images),channel=link.from_socket.name,
                    extension=tex.extension,interpolation=tex.interpolation)
        data['inputs'][name]=item
    return data


def encode(mesh,materials,images):
    require(len(mesh.materials)<=32,'Too many slots')
    slots=[]
    for mat in mesh.materials:
        require(mat is not None,'Empty material slot')
        if mat.name not in materials:
            materials[mat.name]=_mat(mat,images)
        slots.append(mat.name)
    return dict(slots=slots,indices=[f.material_index for f in mesh.polygons],
                uv_active=mesh.uv_layers.active_index if mesh.uv_layers else None,
                sharp=[list(e.vertices) for e in mesh.edges if e.use_edge_sharp],
                normals=[list(c.vector) for c in mesh.corner_normals] if mesh.has_custom_normals else None)


class Resources:
    def __init__(self,payload):
        self.payload=payload
        self.images={}
        self.materials={}
        self.remaining=MAX_PIXELS

    def image(self,name):
        if name in self.images:
            return self.images[name]
        data=self.payload['images'][name]
        w,h=data['width'],data['height']
        require(type(w) is int and type(h) is int and 0<w<=8192 and 0<h<=8192 and
                w*h<=self.remaining and len(data['rgba'])==4*((w*h*16+2)//3),'Invalid image dimensions or budget')
        self.remaining-=w*h
        pixels=array.array('f')
        pixels.frombytes(base64.b64decode(data['rgba'],validate=True))
        if sys.byteorder!='little':
            pixels.byteswap()
        require(len(pixels)==4*w*h and all(map(math.isfinite,pixels)),'Invalid image data')
        im=bpy.data.images.new(name,w,h,alpha=True,float_buffer=True)
        self.images[name]=im
        im.colorspace_settings.name=data['colorspace']
        im.alpha_mode=data['alpha']
        im.pixels.foreach_set(pixels)
        im.update()
        im.pack()
        return im

    def material(self,name):
        if name in self.materials:
            return self.materials[name]
        require(len(self.materials)<128,'Material budget exceeded')
        data=self.payload['materials'][name]
        mat=bpy.data.materials.new(name)
        self.materials[name]=mat
        mat.diffuse_color=_floats(data['color'],4)
        mat.roughness,mat.metallic=_floats([data['roughness'],data['metallic']],2)
        if not data['nodes']:
            return mat
        mat.use_nodes=True
        tree=mat.node_tree
        shader=next(n for n in tree.nodes if n.type=='BSDF_PRINCIPLED')
        for key,val in data['inputs'].items():
            require(key in CHANNELS,'Unknown material channel')
            socket=shader.inputs[key]
            if not isinstance(val,dict):
                require(key!='Normal','Expected normal map')
                socket.default_value=_floats(val,4) if socket.type=='RGBA' else _floats([val],1)[0]
                continue
            tex=tree.nodes.new('ShaderNodeTexImage')
            tex.image=self.image(val['image'])
            tex.extension=val['extension']
            tex.interpolation=val['interpolation']
            tex.location=(-700,-200*len(tree.nodes))
            require(val['channel'] in ('Color','Alpha'),'Unknown texture channel')
            output=tex.outputs[val['channel']]
            if key=='Normal':
                n=tree.nodes.new('ShaderNodeNormalMap')
                n.inputs['Strength'].default_value=_floats([val['strength']],1)[0]
                n.uv_map=val['uv']
                tree.links.new(output,n.inputs['Color'])
                output=n.outputs['Normal']
            tree.links.new(output,socket)
        return mat

    def apply(self,mesh,data):
        if 'slots' not in data:
            return
        slots=data['slots']
        require(len(slots)<=32 and len(data['indices'])==len(mesh.polygons),'Material slots mismatch')
        for name in slots:
            mesh.materials.append(self.material(name))
        for f,i in zip(mesh.polygons,data['indices']):
            require(type(i) is int and 0<=i<max(1,len(slots)),'Material index mismatch')
            f.material_index=i
        if mesh.uv_layers:
            require(type(data['uv_active']) is int and 0<=data['uv_active']<len(mesh.uv_layers),'UV index mismatch')
            mesh.uv_layers.active_index=data['uv_active']
        sharp={tuple(sorted(pair)) for pair in data['sharp']}
        for edge in mesh.edges:
            edge.use_edge_sharp=tuple(sorted(edge.vertices)) in sharp
        mesh.update()
        if data['normals'] is not None:
            vectors=data['normals']
            require(len(vectors)==len(mesh.loops) and all(.999<math.hypot(*_floats(v,3))<1.001 for v in vectors),
                    'Invalid split normals')
            mesh.normals_split_custom_set(vectors)
            mesh.update()

    def rollback(self):
        for mat in self.materials.values():
            bpy.data.materials.remove(mat,do_unlink=True)
        for im in self.images.values():
            bpy.data.images.remove(im,do_unlink=True)

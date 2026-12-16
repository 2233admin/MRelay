# SPDX-License-Identifier: GPL-3.0-only
"""Compact online plans are untrusted data. Expand and validate before approval."""
import json
import math
import re
from . import crew


def _rgb(value):
    if not isinstance(value,str) or not re.fullmatch('#[0-9A-Fa-f]{6}',value):
        raise ValueError('色板需要 #RRGGBB')
    def linear(v):
        return v/12.92 if v<=.04045 else ((v+.055)/1.055)**2.4
    return [linear(x/255) for x in bytes.fromhex(value[1:])]


def decode(text):
    if len(text)>256*1024:
        raise ValueError('计划超过 256 KiB')
    text=text.strip()
    if text.startswith(('```json\n','```\n')) and text.endswith('```'):
        text=text.split('\n',1)[1][:-3]
    raw=json.loads(text)
    if type(raw)!=dict or set(raw)!={'palette','rows','camera','light','review'}:
        raise ValueError('计划字段不匹配')
    for key in ('camera','light','review'):
        crew.validate(key,raw[key])
    if type(raw['palette'])!=dict or not 1<=len(raw['palette'])<=64:
        raise ValueError('色板最多 64 色')
    palette={k:_rgb(v) for k,v in raw['palette'].items()}
    rows=raw['rows']
    if type(rows)!=list or not 1<=len(rows)<=crew.MAX_PARTS:
        raise ValueError('部件行数超限')
    parts=[]
    for line,row in enumerate(rows,1):
        if type(row)!=list or len(row) not in (5,7):
            raise ValueError(f'第 {line} 行需要 5 或 7 项')
        shape,key,pos,size,rot=row[:5]
        if type(key)!=str or key not in palette:
            raise ValueError(f'第 {line} 行色名无效')
        item=dict(shape=shape,color=palette[key],position=pos,size=size,rotation=rot)
        if not crew.check(crew.part,item):
            raise ValueError(f'第 {line} 行几何无效')
        count,step=row[5:] or (1,[0,0,0])
        if type(count)!=int or count<1 or count+len(parts)>crew.MAX_PARTS:
            raise ValueError(f'第 {line} 行展开后数量无效')
        if type(step)==dict:
            if set(step)!={'around','degrees'} or not crew.check(dict(type='array',minItems=2,maxItems=2,
                    items=dict(type='number',minimum=-10000,maximum=10000)),step['around']):
                raise ValueError('环形阵列中心无效')
            delta=step['degrees']
            if type(delta) not in (int,float) or not 0<abs(delta)<=360 or (count-1)*abs(delta)>=360:
                raise ValueError('环形阵列角度无效或重复')
            x,y=step['around']
            dx,dy=pos[0]-x,pos[1]-y
            if count>1 and dx==dy==0:raise ValueError('环形阵列半径为零')
            for n in range(count):
                a=math.radians(n*delta)
                c,s=math.cos(a),math.sin(a)
                parts.append(dict(item,position=[x+c*dx-s*dy,y+s*dx+c*dy,pos[2]],
                                  rotation=[*rot[:2],(rot[2]+n*delta+180)%360-180]))
        else:
            if not crew.check(crew.vector(-10000,10000),step):
                raise ValueError('线性步长无效')
            parts.extend(crew._expand([dict(item,count=count,step=step)]))
    model=dict(source='create',parts=parts)
    crew.validate('model',model)
    return dict(model=model,camera=raw['camera'],light=raw['light'],review=raw['review'])

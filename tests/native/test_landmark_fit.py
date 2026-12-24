# SPDX-License-Identifier: GPL-3.0-only
import sys
from pathlib import Path
import bpy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.automation.modeling_plan import step

def run(views, candidates=None):
    return step(bpy.context,'reference_landmarks',views=views,candidates=candidates)

a = dict(origin='observed',anchor=[50,100],pixels_per_unit=10,
         points=dict(chin=[50,80],eye=[70,60],ear=[90,60]))
b = dict(origin='inferred',anchor=[90,200],pixels_per_unit=20,
         points=dict(chin=[70,160],eye=[90,120],ear=[110,120]))
assert run(dict(front=a))['points']['chin']['xyz'] == [0,None,2]
good = dict(chin=[1,0,0],eye=[2,.5,1],ear=[3,1,1])
bad = dict(good, eye=[2,.5,3])
r = run(dict(front=a,right=b),dict(bad=bad,good=good))
assert r['points']['chin']['xyz'] == [0,-1,2]
assert not r['conflicts'] and r['candidates'][0]['name']=='good'
assert r['candidates'][0]['rms_world'] < 1e-10
assert abs(r['candidates'][0]['scale']-2) < 1e-10
b['points']['eye'][1] += 10
assert run(dict(front=a,right=b))['conflicts'] == ['eye']
assert run(dict(front=a,left=b))['points']['chin']['xyz'] == [0,1,2]
print('LANDMARK SOLVE AND PREFAB RANKING PASS')

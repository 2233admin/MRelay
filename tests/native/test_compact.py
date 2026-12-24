# SPDX-License-Identifier: GPL-3.0-only
"""Run in Blender with --factory-startup -b --python-exit-code 1."""
import json,sys
from itertools import combinations
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools'))
from MRelay.production.compact import decode
from MRelay.automation.native import overlap_groups

for n in (0,1,2,120,121,178,256):
    groups=list(overlap_groups(list(range(n))))
    assert all(len(g)<=120 for g in groups)
    assert {pair for g in groups for pair in combinations(g,2)}==set(combinations(range(n),2))
row=['box','red',[1,0,0],[1,1,1],[0,0,0],4,dict(around=[0,0],degrees=90)]
data=dict(palette={'red':'#ff0000'},rows=[row],camera=dict(motion='orbit',lens=65,frames=96,direction='forward'),
          light=dict(lighting='soft'),review=dict(decision='ready',reason=''))
parts=decode(json.dumps(data))['model']['parts']
assert len(parts)==4 and parts[1]['position'][1]==1 and parts[1]['rotation'][2]==90
for count,step in [(4,dict(around=[1,0],degrees=90)),(257,[1,0,0]),(5,dict(around=[0,0],degrees=90))]:
    row[5:]=[count,step]
    try:decode(json.dumps(data))
    except ValueError:continue
    raise AssertionError('invalid array accepted')
print('COMPACT_PASS')

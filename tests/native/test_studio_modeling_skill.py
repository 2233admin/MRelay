# SPDX-License-Identifier: GPL-3.0-only
"""The Studio agent's copy of the modeling skill must match the backend's own."""
from pathlib import Path

native = Path(__file__).resolve().parents[2] / 'src/mrelay/infheart/native'
bundled, copy = native / 'skills/bundled', native / 'agent_skills/mesh-workflow'
pairs = {f: copy / f.relative_to(bundled / 'mesh-workflow') for f in (bundled / 'mesh-workflow').rglob('*') if f.is_file()}
pairs |= {bundled / key / 'SKILL.md': copy / 'references' / (key + '.md') for key in ('mesh-editing', 'scene-health-check')}
for source, target in pairs.items():
    assert source.read_bytes() == target.read_bytes(), target
print('STUDIO_SKILL_PASS')

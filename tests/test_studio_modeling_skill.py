# SPDX-License-Identifier: GPL-3.0-only
"""Check the Studio update layout without touching a Blender installation."""
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base / 'tools'))
from update_studio import stage_modeling_skill

with TemporaryDirectory() as folder:
    stage = Path(folder)
    source = base / 'MRelay/skills/bundled'
    shutil.copytree(source, stage / 'skills/bundled')
    stage_modeling_skill(stage)
    skill = stage / 'agent_skills/mesh-workflow'
    assert (skill / 'SKILL.md').read_bytes() == (source / 'mesh-workflow/SKILL.md').read_bytes()
    assert (skill / 'references/modeling-tools.md').exists()
    assert (skill / 'references/character.md').exists()
    for key in ('mesh-editing', 'scene-health-check'):
        assert (skill / 'references' / (key + '.md')).is_file()
print('STUDIO_SKILL_PASS')

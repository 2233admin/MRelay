"""Run via Blender background mode on a trusted .blend. Exit 1 on a failed gate."""
import argparse
import bpy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from MRelay.automation.geometry_gate import inspect, summary
from MRelay.automation.pipeline_gate import pipeline_gate

parser = argparse.ArgumentParser()
parser.add_argument('--object', action='append', help='Exact object name. Repeat for multiple objects.')
parser.add_argument('--allow-open', action='store_true')
parser.add_argument('--report', required=True)
parser.add_argument('--limit-exclusive', type=int, default=12000)
for option in ('rig','weights','materials','uv','connected'):
    parser.add_argument('--require-'+option, action='store_true')
opts = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
ctx = bpy.context
targets = [o for o in ctx.view_layer.objects if o.type not in {'CAMERA','LIGHT'}
           and not (o.type == 'EMPTY' and o.instance_type == 'NONE')]
requirements = {k:v for k,v in vars(opts).items() if k.startswith('require_')}
if opts.object:
    result = pipeline_gate(ctx, opts.object, limit_exclusive=opts.limit_exclusive,
                           closed=not opts.allow_open, **requirements)
elif any(requirements.values()) or opts.limit_exclusive != 12000:
    parser.error('Use --object for asset-specific requirements')
else:
    result = inspect(ctx, targets, not opts.allow_open)
path = Path(opts.report)
if path.suffix.lower() != '.json':
    parser.error('report must be a .json file')
path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
print(summary(result))
if not result['passed']:
    raise RuntimeError('Geometry rejected. See ' + str(path))

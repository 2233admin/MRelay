# SPDX-License-Identifier: GPL-3.0-only
"""Blender -b --factory-startup --python-exit-code 1 -P tests/test_pipeline_tool.py

Uses the Studio's real agent dispatcher and result types with the native backend,
both from this checkout.
"""
import json
from importlib.util import module_from_spec, spec_from_file_location
import os
from pathlib import Path
from queue import Queue, Empty
import sys
from threading import Event, Thread
from types import ModuleType, SimpleNamespace


def main():
    import bpy
    assert bpy.app.background
    studio = Path(__file__).resolve().parents[2]/'src/mrelay/infheart'
    source = Path(__file__).resolve().parents[2] / 'src/mrelay/infheart/native'
    # Avoid registering the UI or writing to the installed add-on.
    for package, path in [('MRelayCheck', studio.parent), ('MRelayCheck.infheart', studio),
                          ('MRelayCheck.infheart.src', studio / 'src')]:
        module = ModuleType(package)
        module.__path__ = [str(path)]
        module.__file__ = str(path / '__init__.py')
        module.__package__ = package
        sys.modules[package] = module
    spec = spec_from_file_location('MRelayCheck.infheart.native', source / '__init__.py')
    package = module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    from MRelayCheck.infheart.native.mcp import studio_tools as tools
    assert Path(tools.__file__).resolve() == source / 'mcp/studio_tools.py'
    assert tools.modeling_active(SimpleNamespace(active_skills=[dict(name="mesh-workflow",source="bundled")]))
    assert not tools.modeling_active(SimpleNamespace(active_skills=[dict(name="mesh-workflow",source="user")]))
    queue = Queue()
    runner = tools.MainThreadRunner(dispatcher=queue.put)
    tools.MainThreadRunner = lambda: runner
    session = SimpleNamespace(interaction_mode='execute')
    class Approval:
        deny = False
        requests = []

        def approve_mcp_call(self, session, **request):
            assert request['annotations'] == {'destructiveHint': True}
            self.requests.append(request)
            if self.deny:
                raise RuntimeError("denied")

    approval = Approval()
    provider = tools.StudioTools(lambda: True, approval)
    name = 'mrelay_pipeline_gate'
    step = 'mrelay_model_step'
    assert any(t['function']['name'] == name for t in provider.get_openai_tools(session))
    args = dict(names=[bpy.context.object.name])

    def call(params, error=False, cancel=False, tool=name):
        result = []
        flag = Event()
        if cancel:
            flag.set()
        worker = Thread(target=lambda: result.append(
            provider.call(session, tool, json.dumps(params), flag, timeout=5)))
        worker.start()
        while worker.is_alive():
            try:
                queue.get(timeout=.05)()
            except Empty:
                pass
        worker.join()
        assert result and result[0].is_error == error, result
        if not error:
            return json.loads(result[0].text)

    assert call(args)['passed']
    report = call(dict(args, limit_exclusive=12))
    assert not report['passed'] and report['routing']['next'] == 'repair'
    assert report['routing']['tasks'][0]['code'] == 'budget'
    for bad in ({}, [], dict(args, tool='cleanup'), dict(args, names=[]),
                dict(args, closed=1), dict(args, limit_exclusive=True),
                dict(args, names=['missing']), dict(args, require_weights='no')):
        call(bad, error=True)
    call(args, error=True, cancel=True)
    create = dict(tool='quad_sphere', params=dict(steps=4, radius=1.0))
    assert 'target' in call(dict(tool='cleanup', describe=True), tool=step)['signature']
    for bad in (dict(tool='save_document'), dict(tool='eval', describe=True),
                dict(tool='cleanup', params=[]), dict(create, describe=1),
                dict(create, params=dict(tool='run')), dict(create, script='x'),
                dict(create, params=dict(radius=float('inf')))):
        call(bad, tool=step, error=True)
    before = set(bpy.data.objects.keys())
    tools.background_route = lambda session: 'blender'
    call(create, tool=step, error=True)
    assert not approval.requests
    approval.deny = True
    create['scene_route'] = 'user_asked'
    call(create, tool=step, error=True)
    assert len(approval.requests) == 1 and set(bpy.data.objects.keys()) == before
    approval.deny = False
    made = call(create, tool=step)
    new = made['operation']['object']
    assert made['passed'] and new not in before
    checked = call(dict(names=[new]))
    assert checked['passed'] and checked['triangles'] == 192
    assert len(approval.requests) == 2 and json.loads(approval.requests[-1]['arguments_json']) == create
    session.interaction_mode = 'plan'
    call(args, error=True)
    call(create, tool=step, error=True)
    session.interaction_mode = 'execute'
    provider.enabled = lambda: False
    call(args, error=True)
    call(create, tool=step, error=True)
    assert len(approval.requests) == 2 and set(bpy.data.objects.keys()) == before | {new}
    assert len(bpy.data.objects[args['names'][0]].data.polygons) == 6
    print('PIPELINE_TOOL_PASS')


if __name__ == '__main__':
    main()

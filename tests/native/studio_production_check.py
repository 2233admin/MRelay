# SPDX-License-Identifier: GPL-3.0-only
"""Blender -P check for an isolated, unsaved Studio startup scene only."""
import json
import tempfile
import threading
import traceback
from pathlib import Path

import bpy


def submit(router, session):
    try:
        result = router.call(session, "mrelay_production",
                             json.dumps(dict(action="stage", source="selection", wait_for_result=True)),
                             threading.Event(), timeout=90)
        assert not result.is_error, result.text
        assert "batch/" in result.text and "look/angles" in result.text and "look/image" in result.text
        assert len(result.images) == 1 and result.images[0].data
        print("STUDIO_PRODUCTION_PASS", flush=True)
    except Exception:
        traceback.print_exc()


def start():
    from MRelayStudio.src.ui.internal_header import current
    from MRelayStudio.native import automation
    from MRelayStudio.native.mcp.studio_tools import wait_for_production

    ctx = bpy.context
    wm = ctx.window_manager
    st, run = wm.mr_studio, wm.mr_run
    assert not bpy.data.filepath and not st.proposal and not automation.active
    assert len(ctx.selected_objects) == 1 and ctx.selected_objects[0].type == "MESH"
    before = [(o.session_uid, o.data.session_uid if o.data else None) for o in ctx.scene.objects]
    wm.mrelay.root = tempfile.mkdtemp()
    run.preview = run.isolated = run.usd = False
    run.gap = 0.5
    area = next(a for a in ctx.screen.areas if a.type == "VIEW_3D")
    region = next(r for r in area.regions if r.type == "WINDOW")

    def approve():
        if not st.proposal:
            return 0.1
        plan = json.loads(st.proposal)
        assert plan["model"] == {"source": "selection", "parts": []}
        assert plan["camera"]["motion"] == plan["light"]["lighting"] == "keep"
        assert run.use_rust and run.rust_launch and not automation.active
        assert wait_for_production("unrelated", 5).check().is_error
        assert wait_for_production(st.session_id, 5).check() is None
        with ctx.temp_override(area=area, region=region):
            result = bpy.ops.mrelay.production(action="start")
            assert result == {"FINISHED"}
        bpy.app.timers.register(finished, first_interval=0.2)

    def finished():
        if automation.active:
            return 0.2
        assert run.result_id == st.session_id and run.result_outcome == "finished", run.status
        assert before == [(o.session_uid, o.data.session_uid if o.data else None) for o in ctx.scene.objects]
        assert (Path(run.destination) / "rust.json").is_file()
        print("STUDIO_APPROVAL_PASS", flush=True)

    with ctx.temp_override(area=area, region=region):
        panel = current(ctx).agent_panel
        threading.Thread(target=submit, args=(panel.service.tools, panel._current_session()), daemon=True).start()
    bpy.app.timers.register(approve, first_interval=0.2)


bpy.app.timers.register(start, first_interval=4)

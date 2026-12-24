# SPDX-License-Identifier: GPL-3.0-only
"""Run with Blender -P in an isolated Studio startup scene. No model or new objects required."""
import json
import threading
import traceback

import bpy


def exercise(router, session):
    def call(tool, args, error=False):
        result = router.call(session, tool, json.dumps(args), threading.Event(), timeout=30)
        assert result.is_error == error, result.text
        return result

    try:
        names = {item["function"]["name"] for item in router.get_openai_tools(session)}
        assert {"mrelay_rust", "mrelay_production"} <= names
        call("mrelay_rust", {"op": "scene"})
        call("mrelay_rust", {"op": "batch", "args": {"steps": [{"op": "scene", "args": {}}] * 2}})
        assert call("mrelay_rust", {"op": "look", "args": {"view": "angles"}}).images
        call("mrelay_rust", {"op": "batch", "args": {"steps": [{"op": "exec"}]}}, error=True)
        plan = dict(action="stage", model=dict(source="selection", parts=[]),
                    camera=dict(motion="keep", lens=50, frames=24, direction="forward"),
                    light=dict(lighting="keep"), review=dict(decision="ready", reason=""))
        call("mrelay_rust", {"op": "scene", "args": {"frame_current": 7}}, error=True)
        call("mrelay_production", {"action": "stage", "source": "selection", "parts": [{}]}, error=True)
        call("mrelay_production", {"action": "stage", "source": "selection", "parts": []})
        call("mrelay_production", plan, error=True)
        assert json.loads(call("mrelay_production", {"action": "status"}).text)["pending"]
        print("STUDIO_CHAT_PASS", flush=True)
    except Exception:
        traceback.print_exc()


def start():
    from MRelayStudio.src.ui.internal_header import current
    from MRelayStudio.native.mcp.studio_tools import plan_from_chat
    from MRelayStudio.native import automation
    simple = plan_from_chat({"action": "stage", "source": "selection"})
    automation.validate(simple)
    assert simple["model"] == {"source": "selection", "parts": []}
    assert simple["camera"]["motion"] == simple["light"]["lighting"] == "keep"
    explicit = dict(simple, action="stage", light={"lighting": "rim"})
    assert plan_from_chat(explicit)["light"]["lighting"] == "rim"
    assert plan_from_chat(dict(explicit, source="selection", wait_for_result=True)) == plan_from_chat(explicit)
    try:
        plan_from_chat(dict(explicit, source="selection", model={"source": "create", "parts": []}))
    except ValueError:
        pass
    else:
        raise AssertionError("Conflicting model sources were accepted")
    ctx = bpy.context
    assert not bpy.data.filepath and ctx.selected_objects and not ctx.window_manager.mr_studio.proposal
    with ctx.temp_override(area=next(a for a in ctx.screen.areas if a.type == "VIEW_3D")):
        panel = current(ctx).agent_panel
        threading.Thread(target=exercise, args=(panel.service.tools, panel._current_session()), daemon=True).start()


bpy.app.timers.register(start, first_interval=4)

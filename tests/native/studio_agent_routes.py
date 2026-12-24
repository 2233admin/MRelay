# SPDX-License-Identifier: GPL-3.0-only
"""Run in an isolated Blender factory startup with Studio enabled."""
import json
import tempfile
import threading
import traceback

import bpy


def check(router, root):
    from MRelayStudio.src.studio.agent.acp.scene import SceneBridge
    from MRelayStudio.src.studio.agent.sessions import Session

    bridge = None
    try:
        cancel = threading.Event()
        for route in ("chat", "subagent", "direct", "acp"):
            session = Session(kind="subagent", parent_session_id=root.id) if route == "subagent" else Session()
            session.project_id, session.project_path = root.project_id, root.project_path
            session.api_messages.append({"role": "user", "content": "检查场景"})
            turn = router.start_turn(session, cancel)
            if route == "acp":
                bridge = SceneBridge(session, router)
                bridge.begin(lambda: True, lambda *_: None)
                def call(name, raw):
                    return bridge.call(None, name, raw, cancel, timeout=30)
                schemas = lambda: bridge.get_openai_tools(None)
            elif route == "direct":
                def call(name, raw):
                    return router.call(session, name, raw, cancel, timeout=30)
                schemas = lambda: router.get_openai_tools(session)
            else:
                call, schemas = turn.call, turn.get_openai_tools

            def invoke(name, /, **args):
                assert name in {t["function"]["name"] for t in schemas()}, (route, name)
                result = call(name, json.dumps(args))
                assert not result.is_error, (route, name, result.text[:160])
                return result.text

            assert "mrelay_production" in invoke("mrelay_find_tools", query="production")
            assert "rust-production-review" in invoke("skill_search", query="rust-production-review")
            assert "mrelay_production" in invoke("skill_load", name="rust-production-review")
            assert "pending" in invoke("mrelay_production", action="status")
            assert invoke("mrelay_rust", op="scene", args={})
            report = invoke("verify_scene_contract", capture_viewport=False, criteria=[
                dict(id="cube", type="object_exists", name="Cube", object_type="MESH")])
            assert json.loads(report)["status"] == "passed"
            assert invoke("skill_load", name="addon-development")
            assert invoke("skill_read_resource", name="addon-development", path="references/verification.md")
            session.interaction_mode = "plan"
            assert not {"mrelay_production", "mrelay_rust", "mrelay_find_tools"} & {
                t["function"]["name"] for t in schemas()}
            assert call("mrelay_rust", '{"op":"scene"}').is_error
            print("ROUTE_PASS", route, flush=True)
    except Exception:
        traceback.print_exc()
    finally:
        if bridge:
            bridge.close()
        print("ROUTES_DONE", flush=True)


def start():
    from MRelayStudio.src.ui.internal_header import current
    ctx = bpy.context
    assert not bpy.data.filepath
    ctx.window_manager.mrelay.root = tempfile.mkdtemp()
    with ctx.temp_override(area=next(a for a in ctx.screen.areas if a.type == "VIEW_3D")):
        panel = current(ctx).agent_panel
        threading.Thread(target=check, args=(panel.service.tools, panel._current_session()), daemon=True).start()


bpy.app.timers.register(start, first_interval=4)

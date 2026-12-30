# SPDX-License-Identifier: GPL-3.0-only
"""Studio chat provider. Agent workers never touch Blender or block its timer."""
import base64
import json
import time
from pathlib import Path

import bpy

from ...src.studio.agent.creation_strategy import background_route
from ...src.studio.agent.mcp.client import MCPImage, MCPToolResult
from ...src.studio.agent.tools.main_thread import DeferredJob, MainThreadRunner, STATUS_DONE
from .. import automation, mcp, project
from ..automation.geometry_gate import LIMIT, MAX_LIMIT
from ..production import crew, studio

NAME = mcp.rust.NAME
READ = {"scene", "inspect", "look", "measure"}
OPS = READ | {"batch", "object", "set", "modifier", "material",
              "mesh_edit", "nodes", "uv", "animate", "stage"}
ROUTES = {"layout", "fallback", "user_asked"}
MODEL_CREATORS = frozenset({"reference_character", "reference_blockout", "quad_sphere", "decal_match", "ink_compose", "punch_contours"})
MODEL_STEPS = MODEL_CREATORS | {"reference_crop", "reference_curve_fit", "reference_landmarks", "reference_review", "cleanup", "boolean", "fuse", "rebuild", "profile_band",
                                "center_mesh", "curve_batch"}


def schema(name, description, properties, required):
    return dict(type="function", function=dict(name=name, description=description,
                parameters=dict(type="object", properties=properties, required=required, additionalProperties=False)))


GATE_PARAMS = dict(
    names=dict(type="array", items=dict(type="string", minLength=1),
               minItems=1, uniqueItems=True, description="Explicit mesh names in the current view layer."),
    limit_exclusive=dict(type="integer", minimum=1, maximum=MAX_LIMIT, default=LIMIT),
    closed=dict(type="boolean", default=True),
    require_connected=dict(type="boolean", default=False, description="One surface island per mesh."),
    require_rig=dict(type="boolean", default=False),
    require_weights=dict(type="boolean", default=False, description="Also requires a deforming armature."),
    max_influences=dict(type="integer", minimum=1, default=4),
    require_materials=dict(type="boolean", default=False),
    require_uv=dict(type="boolean", default=False),
)


def pipeline_result(args):
    """Main-thread only. No model-supplied operation name or script is dispatched."""
    from ..automation.pipeline_gate import pipeline_gate
    bpy.context.view_layer.update()
    report = pipeline_gate(bpy.context, **args)
    return MCPToolResult(json.dumps(report, ensure_ascii=False, allow_nan=False))


def _unique_fields(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("工具参数不能包含重复字段")
    return obj


NO_TARGET = {"quad_sphere", "ink_compose", "reference_character", "reference_blockout", "reference_review", "reference_landmarks", "reference_crop"}


def validate_model_step(args):
    tool = args.get("tool")
    params = args.get("params", {})
    describe = args.get("describe", False)
    if not isinstance(tool, str) or tool not in MODEL_STEPS:
        raise ValueError("未开放此建模操作")
    if args.keys() - {"tool", "params", "describe", "scene_route"} or type(describe) is not bool:
        raise ValueError("建模操作参数错误")
    if "scene_route" in args and args["scene_route"] not in ROUTES:
        raise ValueError("无效的场景路径")
    if not isinstance(params, dict) or (describe and params) or {"tool", "ctx"} & params.keys():
        raise ValueError("请仅为执行操作提供 params 对象")
    # Reject NaN, +/-Infinity and overflowing JSON exponents at every nesting level.
    json.dumps(params, allow_nan=False)
    if not describe:
        for key in ("target", "source", "reference"):
            if key in params and (not isinstance(params[key], str) or not params[key]):
                raise ValueError("请使用非空对象名称")
        if tool not in NO_TARGET and "target" not in params:
            raise ValueError("请指定 target")
        if (tool == "boolean") != ("source" in params):
            raise ValueError("仅 boolean 要求指定 source")
        if tool in NO_TARGET and "target" in params:
            raise ValueError("该操作不接收 target")
    return tool, params, describe


def model_result(tool, params, describe):
    """Main-thread only. Keep the full planner and its maintenance actions private."""
    from ..automation import modeling_plan as mp
    if describe:
        signature = mp.catalog()[tool].replace("(ctx, obj,", "(ctx, target,")
        result = dict(tool=tool, signature=signature, read_only=True,
                      usage="Omit ctx. Pass object names as strings inside params.")
    else:
        result = mp.step(bpy.context, tool, **params)
    if tool in ("reference_review", "reference_crop") and not describe:
        images = [MCPImage(data, "image/png") for data in result.pop("previews").values()]
        return MCPToolResult(json.dumps(result, ensure_ascii=False, allow_nan=False), images=images)
    return MCPToolResult(json.dumps(result, ensure_ascii=False, allow_nan=False))


TOOLS = {
    "mrelay_model_step": schema("mrelay_model_step",
        "Describe or run one allowlisted modeling operation. First use tool and describe=true "
        "without params to get its signature. For edits put all arguments including target "
        "and boolean source in params. Use scene_route only for layout, fallback or explicit "
        "user request on a background route. Read passed and operation, refresh topology after "
        "edits. Start from reference_blockout for measured shapes, lofts, paths and view comparison. "
        "Use reference_crop for image regions before modeling and reference_landmarks for calibrated points and prefab fits. "
        "Use reference_curve_fit with target and bindings to preview cage deformation. Reuse topology with apply=true to commit. "
        "Use reference_review with objects and calibrated views or a blockout collection to recheck edited meshes. For garments and hair supply layers instead, each with objects, views and optional depth-tested occluders. "
        "Use objects with inspect_angles=[[45,15],[-45,-15]] for unscored oblique inspection and mesh crossings without annotations. "
        "reference_character builds a chibi maid draft from a loaded image name, normalized bounds, chin Y, hair swatch and optional guides. Read the Skill reference first. "
        "Check the resulting meshes with mrelay_pipeline_gate before acceptance.",
        dict(tool=dict(type="string", enum=sorted(MODEL_STEPS)), params=dict(type="object"),
             describe=dict(type="boolean", default=False),
             scene_route=dict(type="string", enum=sorted(ROUTES))), ["tool"]),
    "mrelay_pipeline_gate": schema("mrelay_pipeline_gate",
        "Read-only quality check of explicitly named object-mode meshes at the current frame. "
        "Use after modeling or repairs. Budget applies to total evaluated triangles, strictly below "
        "limit_exclusive. Read passed and routing.tasks. A repair verdict is a valid result and "
        "does not authorize edits. Recheck the same scope and requirements after each repair.",
        GATE_PARAMS, ["names"]),
    "mrelay_rust": schema("mrelay_rust",
        "Use for live Blender operations. Start with scene, combine edits in batch "
        "{steps:[{op, args}], atomic:true}. Scene is READ ONLY, never pass frame_current. "
        "To change time and verify in one batch: steps=[{op:'animate',args:{action:'range',frame:N}},"
        "{op:'scene',args:{}}]. Use measure {action:'check'} and "
        "look {view:'angles'} for visual feedback. Omit stats unless view='image'. Set describe=true for an op's schema. "
        "When background creation is active, use scene_route only for layout, fallback or explicit user request.",
        dict(op=dict(type="string", enum=sorted(OPS)), args=dict(type="object"),
             describe=dict(type="boolean"), scene_route=dict(type="string", enum=sorted(ROUTES))), ["op"]),
    "mrelay_production": schema("mrelay_production",
        "Stage a Blender production plan from chat, or check status. For current selection use "
        "{action:'stage',source:'selection'}. Camera and light default to keep. For new parts provide "
        "model:{source:'create',parts:[...]}. New parts use XYZ "
        "degrees, full dimensions and linear RGB. No edits until the user approves in 制作计划. "
        "For Rust review of current selection with unchanged lights/camera, call this FIRST: "
        "{action:'stage',source:'selection',wait_for_result:true}. It snapshots selection, runs Rust "
        "batch, four views and pixel checks after approval. No separate summary or look needed. "
        "For execution after user approval, set wait_for_result=true on stage to get the actual "
        "Rust checks and four-view image in this same call. For a draft only, omit it. "
        "After completion use verify_scene_contract against the snapshot before answering. "
        "Do not repeat as direct edits. Never claim execution from a pending result.",
        dict(action=dict(type="string", enum=["stage", "status"]), source=dict(type="string", enum=["selection"]),
             wait_for_result=dict(type="boolean"),
             **{k: v[1] for k, v in crew.ROLES.items()}), ["action"]),
}


def show_plan():
    for window in bpy.context.window_manager.windows:
        for area in window.screen.areas:
            if area.type != "VIEW_3D":
                continue
            region = next((r for r in area.regions if r.type == "WINDOW"), None)
            if region:
                with bpy.context.temp_override(window=window, area=area, region=region):
                    bpy.context.window_manager.mr_studio.section = "PLAN"
                    bpy.ops.wm.call_panel(name="MRELAY_PT_plan", keep_open=True)
                return


def draw_plan_link(widgets, imgui):
    st = bpy.context.window_manager.mr_studio
    if st.proposal or automation.active:
        from ...src.timer import Timer
        label = "审阅制作计划" if st.proposal else "查看制作进度"
        if widgets.button(label + "##MRelayPlan", (imgui.get_content_region_avail()[0], 0)):
            Timer.put(show_plan)


def plan_from_chat(args):
    """Expand a selection shorthand without discarding custom settings or new parts."""
    data = dict(args)
    data.pop("wait_for_result", None)
    if data.pop("action", None) != "stage":
        raise ValueError("Use action=stage or status")
    if data.get("source") == "selection":
        if "model" in data:
            if not isinstance(data["model"], dict) or data["model"].get("source") != "selection":
                raise ValueError("Conflicting model sources")
            data.pop("source")
        else:
            data["model"] = dict(source=data.pop("source"), parts=data.pop("parts", []))
    if "model" not in data or set(data) - set(crew.ROLES):
        raise ValueError("For selected objects use {action:'stage',source:'selection'}; otherwise provide model")
    if data["model"] == {"source": "selection"}:
        data["model"] = dict(source="selection", parts=[])
    if data.get("camera") in ("keep", {"motion": "keep"}) or "camera" not in data:
        data["camera"] = dict(motion="keep", lens=50, frames=24, direction="forward")
    if data.get("light") == "keep" or "light" not in data:
        data["light"] = dict(lighting="keep")
    data.setdefault("review", dict(decision="ready", reason=""))
    return data


def production_result(run):
    finished = run.result_outcome == "finished"
    folder = Path(run.destination)
    report = [run.status, run.receipt] if finished else [run.status or "制作已停止"]
    images = []
    audit = folder / "rust.json"
    if run.destination and audit.is_file():  # a run that was stopped says what was found up to there
        calls = json.loads(audit.read_text(encoding="utf-8"))
        report.append("Rust: " + ", ".join(c["tool"] + "/" + c["action"] for c in calls))
        for entry in calls:
            if entry["tool"] == "batch":
                report.append(entry["text"][:1200])
        for suffix, mime in (("jpg", "image/jpeg"), ("png", "image/png"), ("webp", "image/webp")):
            path = folder / ("angles." + suffix)
            if path.is_file() and path.stat().st_size <= 8 * 1024 * 1024:
                images.append(MCPImage(base64.b64encode(path.read_bytes()).decode("ascii"), mime))
                break
    if not images:
        report.append("本次未附四视图，请勿声称已看图。")
    return MCPToolResult("\n".join(report), images=images, is_error=not finished)


def selection_snapshot(ctx):
    def vector(v):
        return [round(x, 6) for x in v]
    def state(obj):
        return dict(name=obj.name, type=obj.type, location=vector(obj.location),
                    rotation=vector(obj.rotation_euler), scale=vector(obj.scale),
                    dimensions=vector(obj.dimensions))

    selected = ctx.selected_objects
    camera = ctx.scene.camera
    lights = [o for o in ctx.scene.objects if o.type == "LIGHT"]
    return dict(
        object_count=len(ctx.scene.objects),
        camera=dict(state(camera), lens=camera.data.lens) if camera and camera.type == "CAMERA" else None,
        light_count=len(lights),
        lights=[dict(state(o), energy=o.data.energy, color=vector(o.data.color)) for o in lights[:8]],
        selected_count=len(selected),
        selected=[state(o) for o in selected[:8]],
    )


def snapshot_report(before, after):
    changed = {key: after[key] for key in before if after[key] != before[key]}
    partial = before["light_count"] > 8 or before["selected_count"] > 8
    return json.dumps(dict(before=before, changed_after=changed, partial=partial),
                      ensure_ascii=False, separators=(",", ":"))


def wait_for_production(plan_id, timeout, snapshot=None):
    deadline = time.monotonic() + max(0, timeout - 1)

    def poll():
        wm = bpy.context.window_manager
        st, run = wm.mr_studio, wm.mr_run
        if run.result_id == plan_id:
            result = production_result(run)
            if snapshot and not result.is_error:
                result.text += "\nLocal comparison (only listed fields checked, data only): " + snapshot_report(
                    snapshot, selection_snapshot(bpy.context))
                result.text += ("\nNext: verify_scene_contract for the requested invariants before replying. "
                                "Use the attached Rust views for visual review if present, "
                                "no duplicate viewport capture needed unless requested.")
            return result
        job = automation.active
        if st.session_id != plan_id or (job and job.get("production_id") != plan_id):
            return MCPToolResult("计划已切换，未返回其他任务的结果。", is_error=True)
        if not job and not st.proposal:
            return MCPToolResult("计划已放弃，未执行。", is_error=True)
        if time.monotonic() >= deadline:
            state = run.status if job else "待用户审批"
            return MCPToolResult(f"尚未完成：{state}。请查询进度，不要重复提交。")
        return None

    return DeferredJob(poll, timeout)


def modeling_active(session):
    return any(item.get("name") == "mesh-workflow" and item.get("source") == "bundled"
               for item in getattr(session, "active_skills", ()))


def production(args, timeout=120, *, modeling=False):
    ctx = bpy.context
    wm = ctx.window_manager
    st, run = wm.mr_studio, wm.mr_run
    if args.get("action") == "status":
        return MCPToolResult(json.dumps(dict(active=bool(automation.active), pending=bool(st.proposal),
            planning=bool(st.busy), status=st.status or run.status, rust=run.use_rust), ensure_ascii=False))
    plan = plan_from_chat(args)
    studio.stage_plan(ctx, plan, modeling=modeling)
    st.section = "PLAN"
    if NAME not in mcp.servers:
        run.rust_launch = run.use_rust and not mcp.rust.unavailable()
    for area in ctx.screen.areas if ctx.screen else ():
        area.tag_redraw()
    if args.get("wait_for_result") is True:
        snapshot = selection_snapshot(ctx) if plan["model"]["source"] == "selection" else None
        return wait_for_production(st.session_id, timeout, snapshot)
    if not run.use_rust or (NAME not in mcp.servers and not run.rust_launch):
        return MCPToolResult(st.status + "。点击聊天里的「审阅制作计划」确认 Blender 本地制作设置。")
    return MCPToolResult(st.status + "。点击聊天里的「审阅制作计划」确认 Rust 执行与复核设置。")


def validate_op(op, params):
    if op not in OPS or not isinstance(params, dict) or "instance" in params:
        raise ValueError("仅支持当前 Blender 的场景工具")
    if op == "scene" and {"frame", "frame_current"} & params.keys():
        raise ValueError("scene is read-only. Use animate {action:'range',frame:N} then scene {} in batch")
    if op != "batch":
        return [op]
    steps = params.get("steps")
    if not isinstance(steps, list) or not steps or len(steps) > 256:
        raise ValueError("批量操作需要 1 至 256 步")
    names = []
    for step in steps:
        if not isinstance(step, dict) or set(step) - {"op", "args"} or step.get("op") in ("batch", "look"):
            raise ValueError("不支持嵌套批量操作或批内截图")
        names.extend(validate_op(step.get("op"), step.get("args", {})))
    return names


def rust_job(op, params, describe, write, timeout):
    root = project(bpy.context.window_manager.mrelay)
    if automation.active or NAME in mcp.busy or (mcp.servers and mcp.base != root):
        raise ValueError("请等待制作完成，或检查当前项目的 MCP 连接")
    scene = bpy.context.scene.session_uid
    owned = NAME not in mcp.servers
    if owned:
        mcp.base = root
        mcp.connect(NAME, native_write=write)
    client = mcp.servers[NAME]
    sent = False

    def cleanup():
        if owned and mcp.servers.get(NAME) is client:
            if NAME in mcp.busy:
                return 0.2
            mcp.disconnect(NAME)

    def release():
        # The next tool can start on the same timer tick. Never leave a delayed
        # disconnect behind for a connection the next call might reuse.
        if cleanup() is not None:
            bpy.app.timers.register(cleanup, first_interval=0.2)

    def poll():
        nonlocal sent
        if client is not mcp.servers.get(NAME) or bpy.context.scene.session_uid != scene:
            return MCPToolResult("连接或场景已切换，请核对结果", is_error=True)
        if NAME in mcp.busy:
            return None
        if client.status != "ready":
            return MCPToolResult(mcp.results.get(NAME) or "Rust 连接失败", is_error=True)
        if not sent:
            if describe:
                spec = next((t for t in client.tools if t["name"] == op), None)
                return MCPToolResult(json.dumps(spec, ensure_ascii=False), is_error=spec is None)
            if write and "--read-only" in client.args:
                return MCPToolResult("当前 Rust 连接为只读，请先断开或切换到编辑模式", is_error=True)
            mcp.invoke(NAME, op, params)
            sent = True
            return None
        result = mcp.responses.get(NAME)
        if result is None:
            return MCPToolResult(mcp.results.get(NAME) or "Rust 无结果", is_error=True)
        images = [MCPImage(i.data, i.mime_type) for i in result.images]
        text = result.text
        if not text or text == "(empty result)":
            text = json.dumps(result.data, ensure_ascii=False)
        return MCPToolResult(text, result.is_error, images)

    return DeferredJob(poll, timeout, release)


class StudioTools:
    def __init__(self, enabled, approval):
        self.enabled = enabled
        self.approval = approval

    def handles(self, name):
        return name in TOOLS

    def marks_call_start(self, name):
        return self.handles(name)

    def get_openai_tools(self, session):
        return list(TOOLS.values()) if self.enabled() and session.interaction_mode != "plan" else []

    def call(self, session, name, arguments_json, cancel, *, timeout=None):
        try:
            if not self.handles(name) or not self.get_openai_tools(session) or cancel.is_set():
                raise ValueError("此会话未启用 Blender 执行工具")
            args = json.loads(arguments_json, object_pairs_hook=_unique_fields)
            if not isinstance(args, dict):
                raise ValueError("工具参数必须是对象")
            limit = 120 if timeout is None else max(0, timeout)
            if name == "mrelay_model_step":
                tool, params, describe = validate_model_step(args)
                if not describe:
                    if tool in MODEL_CREATORS and background_route(session) and args.get("scene_route") not in ROUTES:
                        raise ValueError("使用当前会话的后台创建方式，或提供 scene_route")
                    self.approval.approve_mcp_call(session, server_name=NAME,
                        tool_name="mrelay_model_step." + tool, annotations={"destructiveHint": True},
                        arguments_json=arguments_json, cancel=cancel, timeout=limit)
                    if cancel.is_set() or not self.get_openai_tools(session):
                        raise ValueError("建模操作已取消或不可用")

                def start():
                    return model_result(tool, params, describe)
            elif name == "mrelay_pipeline_gate":
                if "names" not in args or args.keys() - GATE_PARAMS.keys():
                    raise ValueError("请指定 names，且只使用质量检查参数")

                def start():
                    return pipeline_result(args)
            elif name == "mrelay_production":
                def start():
                    return production(args, limit, modeling=modeling_active(session))
            else:
                op, params = args.get("op"), args.get("args", {})
                describe = args.get("describe") is True
                ops = validate_op(op, params) if not describe else validate_op_name(op)
                write = not describe and not set(ops) <= READ
                if write:
                    if "object" in ops and background_route(session) and args.get("scene_route") not in ROUTES:
                        raise ValueError("使用当前会话的后台创建方式，或提供 scene_route")
                    self.approval.approve_mcp_call(session, server_name=NAME, tool_name=op,
                        annotations={"destructiveHint": True}, arguments_json=arguments_json,
                        cancel=cancel, timeout=limit)

                def start():
                    return rust_job(op, params, describe, write, limit)
            status, result = MainThreadRunner().run_deferred(start, cancel, limit)
            if status == STATUS_DONE:
                return result
            message = str(result).strip().splitlines()[-1] if result else "请先核对场景，避免重复执行"
            return MCPToolResult(f"{status}: {message}", is_error=True)
        except (ValueError, TypeError, RuntimeError) as exc:
            return MCPToolResult(str(exc), is_error=True)


def validate_op_name(op):
    if op not in OPS:
        raise ValueError("未知 Rust 工具")
    return [op]

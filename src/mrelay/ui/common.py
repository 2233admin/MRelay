from __future__ import annotations

import datetime
import json
import shutil
from pathlib import Path

import bpy

from ..agent import rust_host
from ..blender import operators, prefs
from ..core.ops import REGISTRY
from . import catalog, logic

# The stdio proxy ships inside the extension, so clients can run it from the installed copy.
SCRIPT = Path(__file__).resolve().parents[1] / "agent" / "mcp_proxy.py"
_BUNDLED_PATTERNS = ("*/python/bin/python3*", "*/python/bin/python.exe", "*/Resources/*/python/bin/python3*")


def python_command() -> str:
    """Blender's bundled interpreter. bpy.app.binary_path_python when the build exposes it; else the
    python next to the Blender binary; else a system python3 as last resort."""
    bundled = getattr(bpy.app, "binary_path_python", "")
    if bundled and Path(bundled).is_file():
        return bundled
    binary = Path(bpy.app.binary_path or "").resolve().parent if bpy.app.binary_path else None
    if binary is not None and binary.is_dir():
        for base in (binary, binary.parent, binary.parent.parent):
            for pattern in _BUNDLED_PATTERNS:
                for found in sorted(base.glob(pattern)):
                    if found.is_file():
                        return str(found)
    return shutil.which("python3") or shutil.which("python") or "python3"


CATEGORY = "MRelay"
LOGS = {"EGRESS": "egress.jsonl", "PROCS": "procs.jsonl", "RUNS": "runs.jsonl"}
SCOPES = ("EGRESS", "PROCS", "RUNS", "JOBS", "CARDS")
cache = logic.Cache()


class Sidebar:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = CATEGORY


def idname(op_id: str) -> str:
    return "mrelay." + op_id.replace(".", "_")


def available(op_id: str) -> bool:
    try:
        REGISTRY.get(op_id)
    except KeyError:
        return False
    return getattr(bpy.types, "MRELAY_OT_" + op_id.replace(".", "_"), None) is not None


def op(layout, key: str, text: str | None = None, icon: str | None = None, **props):
    """Draws a registry operation, or a greyed placeholder while its module has not landed."""
    e = catalog.entry(key)
    props = {**e.props, **props}
    label = e.label if text is None else text
    icon = e.icon if icon is None else icon
    operation = REGISTRY.get(e.id) if available(e.id) else None
    if operation is None or set(props) - {p.name for p in operation.params}:
        hold = layout.operator("mrelay.unavailable", text=label, icon=icon)
        if hold is not None:
            hold.op_id = e.id
        return None
    if text is None and operators.needs_dialog(operation, props):
        label += "…"
    button = layout.operator(idname(e.id), text=label, icon=icon)
    if button is not None:
        for name, value in props.items():
            setattr(button, name, value)
    return button


def section_ready(key: str) -> bool:
    return any(available(e.id) for e in catalog.SECTIONS[key])


def pending(layout, key: str) -> bool:
    """Uniform empty state for a section whose module has not registered anything yet."""
    if section_ready(key):
        return False
    layout.label(text="此功能尚未接入", icon="INFO")
    return True


def log_dir() -> Path:
    return Path(bpy.path.abspath(prefs.get().project_root)).expanduser() / ".mrelay"


def runs() -> list[dict]:
    return cache.get(log_dir() / LOGS["RUNS"])


def runs_in_order() -> list[dict]:
    return cache.get(log_dir() / LOGS["RUNS"], full=True)


def result_line(layout, key: str):
    """Keeps the last failure of this section visible until a later run of the section succeeds."""
    ids = {e.id for e in catalog.SECTIONS[key]}
    record = logic.last_result(runs(), ids)
    if not record or record.get("ok"):
        return
    layout.label(text=f"{op_label(record.get('op', ''))}：{record.get('message') or '失败'}", icon="ERROR")


def op_label(op_id: str) -> str:
    """Catalog wording when one button maps to the id, else the module's own label."""
    labels = [e.label for e in catalog.ENTRIES.values() if e.id == op_id]
    if len(labels) == 1:
        return labels[0]
    try:
        return REGISTRY.get(op_id).label
    except KeyError:
        return op_id


class MRELAY_OT_unavailable(bpy.types.Operator):
    bl_idname = "mrelay.unavailable"
    bl_label = "尚未接入"
    bl_options = {"INTERNAL"}

    op_id: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    @classmethod
    def poll(cls, context):
        cls.poll_message_set("对应模块尚未注册这个操作")
        return False

    @classmethod
    def description(cls, context, properties):
        return f"尚未接入：{properties.op_id}"

    def execute(self, context):
        return {"CANCELLED"}


class MRELAY_OT_copy_client_config(bpy.types.Operator):
    bl_idname = "mrelay.copy_client_config"
    bl_label = "复制客户端配置"
    bl_description = "把 Claude Code 等客户端的 MCP 配置复制到剪贴板"
    bl_options = {"INTERNAL"}

    def execute(self, context):
        if not SCRIPT.is_file():
            self.report({"ERROR"}, "扩展中缺少 mcp_proxy.py，请重新安装")
            return {"CANCELLED"}
        if rust_host.available():
            server = rust_host.client_config(prefs.project_root())
            text = json.dumps({"mcpServers": {"mrelay": server}}, ensure_ascii=False, indent=2)
        else:
            text = logic.client_config(python_command(), str(SCRIPT), str(prefs.project_root()))
        context.window_manager.clipboard = text
        self.report({"INFO"}, "已复制客户端配置")
        return {"FINISHED"}


class MRELAY_PG_log_row(bpy.types.PropertyGroup):
    time: bpy.props.StringProperty()
    title: bpy.props.StringProperty()
    target: bpy.props.StringProperty()
    state: bpy.props.StringProperty()
    detail: bpy.props.StringProperty()
    ok: bpy.props.BoolProperty()
    key: bpy.props.StringProperty()


class MRELAY_PG_ui(bpy.types.PropertyGroup):
    egress: bpy.props.CollectionProperty(type=MRELAY_PG_log_row)
    egress_index: bpy.props.IntProperty()
    procs: bpy.props.CollectionProperty(type=MRELAY_PG_log_row)
    procs_index: bpy.props.IntProperty()
    runs: bpy.props.CollectionProperty(type=MRELAY_PG_log_row)
    runs_index: bpy.props.IntProperty()
    jobs: bpy.props.CollectionProperty(type=MRELAY_PG_log_row)
    jobs_index: bpy.props.IntProperty()
    cards: bpy.props.CollectionProperty(type=MRELAY_PG_log_row)
    cards_index: bpy.props.IntProperty()
    loaded: bpy.props.StringProperty()


def fill(collection, rows: list[logic.Row]):
    collection.clear()
    for r in rows:
        item = collection.add()
        item.name = f"{r.title} {r.target}"
        item.time, item.title, item.target, item.state, item.detail, item.ok, item.key = (
            r.time,
            r.title,
            r.target,
            r.state,
            r.detail,
            r.ok,
            r.key,
        )


def load_logs(state, which: str = "ALL", folder: Path | None = None):
    folder = folder or log_dir()
    labels = {e.id: op_label(e.id) for e in catalog.ENTRIES.values()}
    readers = {
        "EGRESS": lambda: [logic.egress_row(r) for r in logic.tail(folder / LOGS["EGRESS"])],
        "PROCS": lambda: [logic.process_row(r) for r in logic.tail(folder / LOGS["PROCS"])],
        "RUNS": lambda: [logic.run_row(r, labels) for r in logic.tail(folder / LOGS["RUNS"])],
        "JOBS": lambda: [logic.job_row(j) for j in logic.jobs(folder.parent)],
        "CARDS": lambda: logic.cards(folder.parent),
    }
    for scope in SCOPES if which == "ALL" else (which,):
        prop = scope.lower()
        rows, index = getattr(state, prop), getattr(state, prop + "_index")
        keep = rows[index].key if 0 <= index < len(rows) else ""
        fresh = readers[scope]()
        fill(rows, fresh)
        setattr(state, prop + "_index", next((i for i, r in enumerate(fresh) if keep and r.key == keep), 0))
    state.loaded = datetime.datetime.now().strftime("%H:%M:%S")


def after_run(context):
    cache.clear()
    state = getattr(context.window_manager, "mrelay_ui", None)
    if state is not None:
        load_logs(state)


class MRELAY_OT_logs_refresh(bpy.types.Operator):
    bl_idname = "mrelay.logs_refresh"
    bl_label = "刷新记录"
    bl_description = "重新读取项目 .mrelay 目录中的记录"
    bl_options = {"INTERNAL"}

    which: bpy.props.EnumProperty(
        items=[
            ("ALL", "全部", ""),
            ("EGRESS", "出网", ""),
            ("PROCS", "进程", ""),
            ("RUNS", "运行", ""),
            ("JOBS", "任务", ""),
            ("CARDS", "卡牌", ""),
        ],
        options={"SKIP_SAVE"},
    )

    def execute(self, context):
        cache.clear()
        load_logs(context.window_manager.mrelay_ui, self.which)
        return {"FINISHED"}


class MRELAY_UL_log(bpy.types.UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        if self.layout_type == "GRID":
            layout.label(text="", icon="CHECKMARK" if item.ok else "CANCEL")
            return
        row = layout.row(align=True)
        row.label(text="", icon="CHECKMARK" if item.ok else "CANCEL")
        split = row.split(factor=0.3)
        split.label(text=item.time)
        split = split.split(factor=0.45)
        split.label(text=item.title)
        split.label(text=item.target)


def draw_log(layout, context, prop: str, which: str, empty: str):
    state = context.window_manager.mrelay_ui
    row = layout.row(align=True)
    row.label(text=f"最近 {len(getattr(state, prop))} 条" + (f" · {state.loaded}" if state.loaded else ""))
    row.operator("mrelay.logs_refresh", text="", icon="FILE_REFRESH").which = which
    if not getattr(state, prop):
        layout.label(text=empty)
        return
    layout.template_list(
        "MRELAY_UL_log", prop, state, prop, state, prop + "_index", item_dyntip_propname="detail", rows=5
    )
    rows = getattr(state, prop)
    index = getattr(state, prop + "_index")
    if 0 <= index < len(rows):
        col = layout.column()
        col.active = rows[index].ok
        col.label_multiline(text=f"{rows[index].state} · {rows[index].detail}", max_lines=4)


classes = (
    MRELAY_OT_unavailable,
    MRELAY_OT_copy_client_config,
    MRELAY_PG_log_row,
    MRELAY_PG_ui,
    MRELAY_OT_logs_refresh,
    MRELAY_UL_log,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.WindowManager.mrelay_ui = bpy.props.PointerProperty(type=MRELAY_PG_ui)
    operators.after_run.append(after_run)


def unregister():
    if after_run in operators.after_run:
        operators.after_run.remove(after_run)
    del bpy.types.WindowManager.mrelay_ui
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

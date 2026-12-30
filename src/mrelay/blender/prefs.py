from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

import bpy

from ..core import egress, procenv

ROOT = __package__.rsplit(".", 1)[0]
tier_listeners: list = []  # called when the permission tier changes
session_root: Path | None = None  # project of an agent's own Blender, instead of the saved setting


def _tier_changed(_self, _context):
    for listener in tuple(tier_listeners):
        listener()


class MRelaySettings:
    """MRelay's settings; mixed into whichever AddonPreferences class owns the add-on."""

    project_root: bpy.props.StringProperty(
        name="项目目录", subtype="DIR_PATH", default=str(Path.home() / "MRelayProjects" / "default")
    )
    loopback_ports: bpy.props.StringProperty(
        name="本机服务端口", default="8917,8192", description="逗号分隔，只允许连接 127.0.0.1 上的这些端口"
    )
    remote_hosts: bpy.props.StringProperty(
        name="外网白名单", default="", description="逗号分隔的主机名；还需开启联网并逐次确认"
    )
    comfy_port: bpy.props.IntProperty(
        name="ComfyUI 端口",
        default=8192,
        min=1,
        max=65535,
        description="本机 127.0.0.1 上的 ComfyUI 端口，自动登记",
    )
    llm_port: bpy.props.IntProperty(
        name="本机 LLM 端口", default=8917, min=1, max=65535, description="本机 OpenAI 兼容服务端口，自动登记"
    )
    llm_remote_url: bpy.props.StringProperty(
        name="远程 LLM 地址",
        default="",
        description="OpenAI 兼容服务的 https 基地址，如 https://host/v1；主机须在外网白名单中",
    )
    llm_remote_key_env: bpy.props.StringProperty(
        name="LLM 密钥环境变量",
        default="MRELAY_LLM_API_KEY",
        description="保存密钥的环境变量名；密钥本身不写入偏好设置或日志",
    )
    llm_remote_standing: bpy.props.BoolProperty(
        name="对话长期许可",
        default=False,
        description="仅人工开启：允许向上面的远程 LLM 主机发送对话请求，无需逐次确认",
    )
    auto_notify_missed: bpy.props.BoolProperty(
        name="打开项目时记录错过的定时规划",
        default=True,
        description="只写本机通知，不起草计划，不联网",
    )
    auto_acp_check: bpy.props.BoolProperty(
        name="打开项目时检查外部代理是否安装",
        default=False,
        description="只查找 PATH 与登记状态，不启动代理，不检查登录",
    )
    webhook_url: bpy.props.StringProperty(
        name="通知 Webhook 地址",
        default="",
        description="可选：https 地址，主机须在外网白名单中；留空则通知只记录在本机",
    )
    webhook_standing: bpy.props.BoolProperty(
        name="Webhook 长期许可",
        default=False,
        description="仅人工开启：允许向上面的 Webhook 主机转发通知，无需逐次确认",
    )
    programs: bpy.props.StringProperty(
        name="可启动程序", default="", subtype="NONE", description="分号分隔的绝对路径"
    )
    mcp_enabled: bpy.props.BoolProperty(
        name="启动本机 MCP 服务", default=False, description="仅人工开启：外部 Agent 才能通过 127.0.0.1 接入"
    )
    mcp_port: bpy.props.IntProperty(
        name="MCP 端口", default=0, min=0, max=65535, description="0 表示由系统分配"
    )
    auto_tidy: bpy.props.BoolProperty(
        name="小队合并后自动整理场景",
        default=False,
        description="合并小队交接后，把手工部件容器改为组，并把跑偏的原点移回部件中心；只改动本次合并的物体，可撤销",
    )
    autosave_enabled: bpy.props.BoolProperty(
        name="自动保存恢复副本",
        default=True,
        description="定时把当前场景写入项目目录的 .mrelay/autosave，供崩溃后恢复",
    )
    autosave_interval: bpy.props.IntProperty(name="自动保存间隔（秒）", default=120, min=30, max=3600)
    permission_tier: bpy.props.EnumProperty(
        name="Agent 权限",
        items=[
            ("需确认", "需确认", "可撤销操作只能在沙盒中执行；合并需确认"),
            ("自动执行", "自动执行", "可撤销操作直接执行；合并直接执行，删除需确认"),
            ("完全访问", "完全访问", "包括删除和覆盖；出网、进程、云端仍只限人工"),
        ],
        default="需确认",
        update=_tier_changed,
    )
    infheart_standing_hosts: bpy.props.StringProperty(
        name="原版请求长期许可的主机",
        default="",
        description="逗号分隔。原版代码向这些主机发送带内容的请求时无需逐次确认；主机仍须在外网白名单中且已开启联网",
    )

    def draw_mrelay(self, layout):
        col = layout.column()
        col.prop(self, "project_root")
        col.prop(self, "loopback_ports")
        col.prop(self, "comfy_port")
        col.prop(self, "llm_port")
        col.prop(self, "remote_hosts")
        col.prop(self, "llm_remote_url")
        col.prop(self, "llm_remote_key_env")
        col.prop(self, "llm_remote_standing")
        col.label(text="自动动作（打开项目时）")
        col.prop(self, "auto_notify_missed")
        col.prop(self, "auto_acp_check")
        col.prop(self, "webhook_url")
        col.prop(self, "webhook_standing")
        col.prop(self, "programs")
        col.prop(self, "mcp_enabled")
        col.prop(self, "auto_tidy")
        col.prop(self, "mcp_port")
        col.prop(self, "permission_tier")
        col.prop(self, "infheart_standing_hosts")
        col.prop(self, "autosave_enabled")
        col.prop(self, "autosave_interval")
        col.label(text=f"联网：{'已开启' if bpy.app.online_access else '已关闭'}（系统偏好设置）")


class Preferences(MRelaySettings, bpy.types.AddonPreferences):
    bl_idname = ROOT

    def draw(self, context):
        self.draw_mrelay(self.layout)


_owned = False


def get() -> Preferences:
    return bpy.context.preferences.addons[ROOT].preferences


def _items(text: str, sep: str = ",") -> list[str]:
    return [part.strip() for part in text.split(sep) if part.strip()]


def project_root() -> Path:
    path = session_root or Path(bpy.path.abspath(get().project_root)).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def project_file(value: str) -> Path:
    """The file a path parameter means: a relative one is in the project folder, as the check on agents
    reads it, wherever Blender was started. Blender's own leading // stays beside the .blend."""
    if value.startswith("//"):
        return Path(bpy.path.abspath(value)).resolve()
    given = Path(value).expanduser()
    return (given if given.is_absolute() else project_root() / given).resolve()


def abspath(value: str) -> str:
    return bpy.path.abspath(value)


def comfy_port() -> int:
    return get().comfy_port


def llm_port() -> int:
    return get().llm_port


def auto_tidy() -> bool:
    return get().auto_tidy


def permission_tier() -> str:
    return get().permission_tier


def autosave_settings() -> tuple[bool, float]:
    return bool(get().autosave_enabled), float(get().autosave_interval)


def log_dir() -> Path:
    return project_root() / ".mrelay"


def llm_remote_url() -> str:
    return get().llm_remote_url.strip()


def llm_remote_key_env() -> str:
    return get().llm_remote_key_env.strip()


def webhook_url() -> str:
    return get().webhook_url.strip()


def automation_enabled(key: str) -> bool:
    """The on/off switch of one automatic action; with the add-on not registered, its default."""
    from ..automation import actions

    try:
        return bool(getattr(get(), key))
    except KeyError:
        return next(action.default for action in actions.ACTIONS if action.key == key)


def egress_policy() -> egress.Policy:
    p = get()
    listed = {int(x) for x in _items(p.loopback_ports) if x.isdigit()}
    remote = frozenset(x.lower() for x in _items(p.remote_hosts))
    standing = set()
    if p.llm_remote_standing and p.llm_remote_url:
        host = (urlsplit(p.llm_remote_url).hostname or "").lower()
        if host in remote:
            standing.add((host, "llm.chat"))
    for host in _items(p.infheart_standing_hosts):
        if host.lower() in remote:
            standing.add((host.lower(), "infheart.http"))
    if p.webhook_standing and p.webhook_url:
        hook = (urlsplit(p.webhook_url).hostname or "").lower()
        if hook in remote:
            standing.add((hook, "notify.webhook"))
    return egress.Policy(
        loopback_ports=frozenset(listed | {p.comfy_port, p.llm_port}),
        remote_hosts=remote,
        online_access=lambda: bpy.app.online_access,
        log_path=log_dir() / "egress.jsonl",
        standing=frozenset(standing),
    )


def process_policy() -> procenv.Policy:
    registered = {Path(x) for x in _items(get().programs, ";")}
    if bpy.app.binary_path:
        registered.add(Path(bpy.app.binary_path))
    return procenv.Policy(programs=frozenset(registered), log_path=log_dir() / "procs.jsonl")


def runtime():
    from ..agent.runtime import Runtime

    return Runtime(
        project_root=project_root(),
        egress=egress_policy(),
        processes=process_policy(),
        llm_port=llm_port(),
    )


def register(own: bool = True):
    """Register MRelay's own class unless the ported original provides the combined one."""
    global _owned
    _owned = own
    if own:
        bpy.utils.register_class(Preferences)


def unregister():
    global _owned
    if _owned:
        bpy.utils.unregister_class(Preferences)
    _owned = False

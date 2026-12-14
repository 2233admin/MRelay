from __future__ import annotations

from pathlib import Path

import bpy

from ..core import egress, procenv

ROOT = __package__.rsplit(".", 1)[0]


class Preferences(bpy.types.AddonPreferences):
    bl_idname = ROOT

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
    programs: bpy.props.StringProperty(
        name="可启动程序", default="", subtype="NONE", description="分号分隔的绝对路径"
    )

    def draw(self, context):
        col = self.layout.column()
        col.prop(self, "project_root")
        col.prop(self, "loopback_ports")
        col.prop(self, "comfy_port")
        col.prop(self, "llm_port")
        col.prop(self, "remote_hosts")
        col.prop(self, "programs")
        col.label(text=f"联网：{'已开启' if bpy.app.online_access else '已关闭'}（系统偏好设置）")


def get() -> Preferences:
    return bpy.context.preferences.addons[ROOT].preferences


def _items(text: str, sep: str = ",") -> list[str]:
    return [part.strip() for part in text.split(sep) if part.strip()]


def project_root() -> Path:
    path = Path(bpy.path.abspath(get().project_root)).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def abspath(value: str) -> str:
    return bpy.path.abspath(value)


def comfy_port() -> int:
    return get().comfy_port


def llm_port() -> int:
    return get().llm_port


def log_dir() -> Path:
    return project_root() / ".mrelay"


def egress_policy() -> egress.Policy:
    p = get()
    listed = {int(x) for x in _items(p.loopback_ports) if x.isdigit()}
    return egress.Policy(
        loopback_ports=frozenset(listed | {p.comfy_port, p.llm_port}),
        remote_hosts=frozenset(x.lower() for x in _items(p.remote_hosts)),
        online_access=lambda: bpy.app.online_access,
        log_path=log_dir() / "egress.jsonl",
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


def register():
    bpy.utils.register_class(Preferences)


def unregister():
    bpy.utils.unregister_class(Preferences)

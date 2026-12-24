"""Which program answers the native backend's conversations and plans."""

import json

import bpy

_items = []  # Blender keeps no reference to dynamic enum strings


def agent_items(_self, _context):
    from .studio.agent.acp.profiles import profiles
    from .studio.agent.config import AgentConfig

    _items[:] = [("builtin", "本机模型", "随附的本机 ACP Agent")]
    _items.extend((p.key, p.name, p.command) for p in profiles(AgentConfig().acp_agent_configs()).values())
    return _items


def native_command(prefs) -> tuple[str, str]:
    """(program, JSON argument list). An empty program means the bundled local agent."""
    from .studio.agent.acp.profiles import profiles
    from .studio.agent.config import AgentConfig

    key = prefs.mr_external
    profile = None if key in ("", "builtin") else profiles(AgentConfig().acp_agent_configs()).get(key)
    if profile is None:
        return "", "[]"
    return bpy.path.abspath(profile.command), json.dumps(list(profile.args), ensure_ascii=False)

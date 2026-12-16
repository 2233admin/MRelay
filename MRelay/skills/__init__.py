# SPDX-License-Identifier: GPL-3.0-only
"""Project-scoped, non-executing MRelay skill catalogue."""
from pathlib import Path
import json

from .registry import SkillRegistry
from .models import SkillResolutionError
from .invocation import parse_explicit_skill_invocation
from . import content

_registry = None
_root = None
_config = {}
_hook = None


class _Config:
    def __init__(self, root, cfg):
        settings = cfg.get("skills", {})
        if not isinstance(settings, dict) or not isinstance(settings.get("roots", []), list):
            raise ValueError("skills.roots 需要目录列表")
        roots = []
        for entry in settings.get("roots", []):
            if not isinstance(entry, str) or not entry.strip() or entry.startswith(("//", chr(92)*2)):
                raise ValueError("请指定本地技能目录")
            path = Path(entry).expanduser()
            path = path if path.is_absolute() else root / path
            if not path.is_dir():
                raise ValueError(f"找不到技能根目录 {entry}")
            roots.append(str(path.resolve()))
        self.value = dict(settings, roots=roots)

    def skill_settings(self):
        return self.value


def set_reload_hook(callback):
    global _hook
    _hook = callback


def reload(root, config=None, *, notify=True):
    """Refresh a project's configuration. No process launch in this module."""
    global _registry, _root, _config
    root = Path(root).expanduser().resolve()
    file = root / "agent_config.json"
    if config is None:
        if file.exists() and (file.resolve() != file or file.stat().st_size > 1024**2):
            raise ValueError("请使用项目内不超过 1 MiB 的普通 agent_config.json")
        config = json.loads(file.read_text(encoding="utf-8-sig")) if file.is_file() else {}
    if not isinstance(config, dict):
        raise ValueError("agent_config.json 须为 JSON 对象")
    registry = SkillRegistry(_Config(root, config))
    previous = _registry, _root, _config
    _registry, _root, _config = registry, root, config
    try:
        if notify and _hook:
            _hook(root, config)
    except Exception:
        _registry, _root, _config = previous
        raise
    return names()


def _get():
    global _registry
    if _registry is None:
        _registry = SkillRegistry(_Config(Path.cwd(), {}))
    return _registry


def names():
    return [d.identifier for d in _get().definitions() if d.extra_fields.get("user-invocable", True)]


def get_instructions(name, arguments=""):
    from .compat import expand_body
    try:
        definition = _get().resolve(name)
        body = expand_body(definition, arguments)
        if definition.source == 'bundled' and body.lstrip().startswith('<!--'):
            body = body.partition('-->')[2]
        return body.strip()
    except SkillResolutionError as exc:
        raise KeyError(str(exc)) from exc


def expand(text):
    invocation = parse_explicit_skill_invocation(text, _get())
    if not invocation:
        return text
    return get_instructions(invocation.definition.identifier, invocation.remaining_text) + "\n\n" + invocation.remaining_text


def references(name):
    definition = _get().resolve(name)
    return [r.path for r in definition.resources if not r.is_symlink and
            r.path.startswith("references/") and r.path.lower().endswith(".md")]


def get_reference(name, relative):
    directory = _get().resolve(name).root.resolve()
    path = directory / relative
    if (relative not in references(name) or path.resolve() != path or
            not path.is_file() or path.stat().st_size > 512 * 1024):
        raise ValueError("仅能查阅已登记的 Markdown 参考文件")
    return path.read_text(encoding="utf-8-sig")


def register():
    from . import actions, ui
    actions.register()
    ui.register()


def unregister():
    global _registry, _root, _config
    from . import actions, ui
    ui.unregister()
    actions.unregister()
    _registry, _root, _config = None, None, {}
    set_reload_hook(None)

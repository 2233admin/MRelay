"""Build a launch-only DeepSeek Harness patch from Web and Desktop model settings."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from ._yaml import SafeDumper, SafeLoader, YAMLError, compose, serialize
from ._yaml.nodes import MappingNode, Node, ScalarNode, SequenceNode


_TAG = "tag:yaml.org,2002:"
_DATA_TAGS = {_TAG + kind for kind in ("map", "seq", "str", "int", "float", "bool", "null", "merge", "timestamp")}
_MODEL_FIELDS = {
    "llm-pi-ai": "providers",
    "llm-deepseek": "models",
    "llm-deepseek-account": "modelOverrides",
}
_DEEPSEEK_ROUTE_FIELDS = ("baseURL", "apiKeyEnv", "headers")


@dataclass(frozen=True)
class DshModelOverlay:
    directory: tempfile.TemporaryDirectory[str]
    providers: frozenset[str]

    @property
    def path(self) -> Path:
        return Path(self.directory.name) / "dsh-models.yml"

    def close(self) -> None:
        self.directory.cleanup()

    def has_missing_models(self, response: dict) -> bool:
        advertised = {
            group.get("group")
            for option in response.get("configOptions") or ()
            if option.get("id") == "model"
            for group in option.get("options") or ()
            if group.get("options")
        }
        return not self.providers.issubset(advertised)


def missing_model_error(detail: str) -> bool:
    return detail.startswith('no adapter registered for provider "') or (
        detail.startswith('pi-ai provider "') and '" has no configured model "' in detail
    )


def _dsh_home(cwd: Path, env: dict[str, str]) -> Path:
    user_home = Path(env.get("USERPROFILE" if sys.platform == "win32" else "HOME") or Path.home())
    override = env.get("DSH_HOME", "")
    if not override.strip():
        return cwd / user_home / ".dsh"
    if override == "~" or override.startswith(("~/", "~\\")):
        return cwd / user_home / override[2:]
    return cwd / override


def _fields(node: Node | None) -> dict[str, Node]:
    if not isinstance(node, MappingNode):
        return {}
    return {key.value: value for key, value in node.value if isinstance(key, ScalarNode)}


def _map_node(fields: dict[str, Node]) -> MappingNode:
    return MappingNode(_TAG + "map", [(ScalarNode(_TAG + "str", key), value) for key, value in fields.items()])


def _data_only(node: Node) -> bool:
    """Leave executable Cordis expressions in their own profile."""
    pending = [node]
    seen = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.tag not in _DATA_TAGS:
            return False
        if isinstance(current, SequenceNode):
            pending.extend(current.value)
        if isinstance(current, MappingNode):
            for key, value in current.value:
                pending.extend((key, value))
    return True


def _model_entries(data: bytes) -> dict[str, Node | None]:
    document = compose(data, Loader=SafeLoader)
    if document is None:
        return {}
    if not isinstance(document, SequenceNode):
        raise ValueError("Expected a DeepSeek Harness entry list")
    model_config = {}
    for row in document.value:
        fields = _fields(row)
        row_id = fields.get("id")
        if isinstance(row_id, ScalarNode) and row_id.value in _MODEL_FIELDS:
            disabled = fields.get("disabled")
            if isinstance(disabled, ScalarNode) and disabled.tag == _TAG + "bool" and disabled.value.lower() == "true":
                continue
            model_config[row_id.value] = fields.get("config")
    return model_config


def _model_config(command: str, args: tuple[str, ...], cwd: Path, env: dict[str, str]) -> dict[str, Node | None]:
    config = subprocess.run(
        [command, *args, "--dump-config"], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True, timeout=5,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0,
    )
    # The diagnostic dump composes the bundles, profile and home overrides without mounting plugins.
    return _model_entries(config.stdout)


def _web_models(command: str, cwd: Path, env: dict[str, str], home: Path,
                warn: Callable[[str], None]) -> dict[str, Node | None]:
    try:
        if (home / "profiles" / "web" / "cordis.patch.yml").is_file():
            return _model_config(command, ("--profile", "web"), cwd, env)
    except (OSError, subprocess.SubprocessError, ValueError, YAMLError) as exc:
        warn(f"[ACP] Could not load DeepSeek Harness Web models ({type(exc).__name__}).")
    return {}


def _desktop_models(home: Path, warn: Callable[[str], None]) -> dict[str, Node | None]:
    try:
        # The CLI cannot dump the Electron-owned profile. Read its saved settings directly.
        patch = home / "profiles" / "desktop" / "cordis.patch.yml"
        if not patch.is_file():
            return {}
        desktop = _model_entries(patch.read_bytes())
        shared = home / "cordis.patch.yml"
        if desktop and shared.is_file():
            # DSH loads home overrides after the profile, and ACP already sees those entries.
            for row_id, config in _model_entries(shared.read_bytes()).items():
                if config is not None:
                    desktop.pop(row_id, None)
        return desktop
    except (OSError, ValueError, YAMLError) as exc:
        warn(f"[ACP] Could not load DeepSeek Harness Desktop models ({type(exc).__name__}).")
        return {}


def _deepseek_model_updates(row_id: str, field: str, config: Node | None) -> dict[str, Node]:
    source = _fields(config)
    value = source.get(field)
    updates = {field: value} if value is not None and _data_only(value) else {}
    if row_id == "llm-deepseek":
        route = {key: source[key] for key in _DEEPSEEK_ROUTE_FIELDS if key in source}
        if all(_data_only(setting) for setting in route.values()):
            updates.update(route)
    return updates


def _model_changes(web: dict[str, Node | None], desktop: dict[str, Node | None]) -> dict[str, dict[str, Node]]:
    changes = {}
    for row_id, field in _MODEL_FIELDS.items():
        if row_id == "llm-pi-ai":
            providers = _fields(_fields(web.get(row_id)).get(field))
            # Keep the whole Web definition, including the model list and credential reference.
            for key, provider in _fields(_fields(desktop.get(row_id)).get(field)).items():
                providers.setdefault(key, provider)
            literal_providers = {key: provider for key, provider in providers.items() if _data_only(provider)}
            updates = {field: _map_node(literal_providers)} if literal_providers else {}
        else:
            updates = (_deepseek_model_updates(row_id, field, web.get(row_id))
                       or _deepseek_model_updates(row_id, field, desktop.get(row_id)))
        if updates:
            changes[row_id] = updates
    return changes


def dsh_model_overlay(command: str, args: tuple[str, ...], cwd: Path, env: dict[str, str],
                      cancel: threading.Event, folder: Path, *,
                      warn: Callable[[str], None] = lambda _message: None) -> DshModelOverlay | None:
    """Keep an immutable patch for one ACP process, using DSH's own credential lookup."""
    if args[:2] != ("--profile", "acp") and args[:1] not in (("acp",), ("--profile=acp",)):
        return None
    try:
        home = _dsh_home(cwd, env)
        changes = _model_changes(_web_models(command, cwd, env, home, warn), _desktop_models(home, warn))
        if not changes or cancel.is_set():
            return None

        acp = _model_config(command, args, cwd, env)
        patches = []
        synced_providers = frozenset()
        for row_id, updates in changes.items():
            original = acp.get(row_id)
            if row_id not in acp or original is not None and not isinstance(original, MappingNode):
                continue
            config = _fields(original)
            if row_id == "llm-pi-ai":
                providers = config.get("providers")
                if providers is not None and not isinstance(providers, MappingNode):
                    continue
                incoming = _fields(updates["providers"])
                synced_providers = frozenset(incoming)
                updates["providers"] = _map_node({**_fields(providers), **incoming})
            if row_id == "llm-deepseek" and updates.keys() & _DEEPSEEK_ROUTE_FIELDS:
                # Keep the synced endpoint and its credential reference together.
                for key in _DEEPSEEK_ROUTE_FIELDS:
                    config.pop(key, None)
            config.update(updates)
            patches.append(_map_node({"id": ScalarNode(_TAG + "str", row_id), "config": _map_node(config)}))
        if not patches or cancel.is_set():
            return None

        text = serialize(SequenceNode(_TAG + "seq", patches), Dumper=SafeDumper, allow_unicode=True)
        folder.mkdir(parents=True, exist_ok=True)
        directory = tempfile.TemporaryDirectory(dir=folder, ignore_cleanup_errors=True)
        overlay = DshModelOverlay(directory, synced_providers)
        try:
            overlay.path.write_text(text, encoding="utf-8")
        except BaseException:
            overlay.close()
            raise
        return overlay
    except (OSError, subprocess.SubprocessError, ValueError, YAMLError) as exc:
        raise RuntimeError(f"Could not prepare the DeepSeek Harness model patch ({type(exc).__name__}).") from exc

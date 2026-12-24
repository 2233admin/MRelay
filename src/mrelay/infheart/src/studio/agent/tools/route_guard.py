"""Keep new objects on the conversation's background route (Forma or a background Blender).

When a conversation's creation method models in the background, a call that would add a new mesh object in the scene
(an ``add_primitive`` change, a demo's ``add`` step, Python that adds meshes) is turned back with the route to use
instead. The model may still build in the scene when it says why with ``scene_route``:

* ``layout``: floors, walls, terrain and other layout the creation method keeps in the scene;
* ``fallback``: the background route could not make this object;
* ``user_asked``: the user asked for this object to be built in the scene.

The field is advertised on the guarded tools only while a background route is on, and is always removed before a
call reaches its tool. This module does not import bpy.
"""

from __future__ import annotations

from copy import deepcopy
import json
import re

from ..creation_strategy import background_route

SCENE_ROUTE_FIELD = "scene_route"
SCENE_ROUTES = ("layout", "fallback", "user_asked")
GUARDED_TOOLS = frozenset({"apply_scene_changes", "demonstrate", "run_python"})

_MESH_PRIMITIVES = frozenset({"cube", "plane", "uv_sphere", "ico_sphere", "cylinder", "cone", "circle", "monkey",
                              "torus", "grid"})
# Python that adds mesh objects: primitive operators, new mesh data, or objects made from it.
_PYTHON_ADDS_MESH = re.compile(
    r"bpy\.ops\.mesh\.primitive_\w+_add|bpy\.data\.meshes\.new|\.from_pydata\s*\(|bpy\.ops\.object\.add\s*\("
    r"[^)]*MESH")
_FIELD_SCHEMA = {
    "type": "string", "enum": list(SCENE_ROUTES),
    "description": ("Only to add new meshes in the scene while the creation method models in the background: "
                    "layout (floors, walls, terrain), fallback (the background route could not make this object) or "
                    "user_asked."),
}


def adds_mesh(tool_name: str, arguments: dict) -> bool:
    """Whether the call would add a new mesh object to the scene."""
    if tool_name == "apply_scene_changes":
        return any(isinstance(change, dict) and change.get("op") == "add_primitive"
                   and str(change.get("primitive", "")).lower() in _MESH_PRIMITIVES
                   for change in arguments.get("changes") or ())
    if tool_name == "demonstrate":
        return any(isinstance(step, dict) and step.get("action") == "add"
                   for step in arguments.get("steps") or ())
    if tool_name == "run_python":
        return bool(_PYTHON_ADDS_MESH.search(str(arguments.get("code", ""))))
    return False


def _refusal(route: str) -> str:
    where = ("Forma (prepare_forma_model, then apply_forma_model)" if route == "forma"
             else "a background Blender (build_in_background_blender)")
    return (f"Not run: this conversation's creation method models new objects in {where}, and this call adds new "
            "meshes in the scene. Model the object there; its placeholder shows the work, also in Demo. Build in the "
            f"scene only with {SCENE_ROUTE_FIELD} = \"layout\" (floors, walls, terrain), \"fallback\" (the "
            "background route could not make this object) or \"user_asked\".")


def check(session: object, tool_name: str, arguments_json: str) -> tuple[str | None, str]:
    """(refusal or None, the arguments to pass on without ``scene_route``)."""
    if tool_name not in GUARDED_TOOLS:
        return None, arguments_json
    try:
        arguments = json.loads(arguments_json or "{}")
    except (TypeError, ValueError):
        return None, arguments_json
    if not isinstance(arguments, dict):
        return None, arguments_json
    reason = arguments.pop(SCENE_ROUTE_FIELD, None)
    cleaned = json.dumps(arguments, ensure_ascii=False) if reason is not None else arguments_json
    if reason in SCENE_ROUTES or not adds_mesh(tool_name, arguments):
        return None, cleaned
    route = background_route(session)
    if not route:
        return None, cleaned
    return _refusal(route), cleaned


def advertise(session: object, tools: list[dict]) -> list[dict]:
    """``tools`` with ``scene_route`` added to the guarded tools while ``session`` has a background route."""
    if not background_route(session):
        return tools
    result = []
    for schema in tools:
        function = schema.get("function") if isinstance(schema, dict) else None
        properties = (function or {}).get("parameters", {}).get("properties")
        if function is None or function.get("name") not in GUARDED_TOOLS or not isinstance(properties, dict):
            result.append(schema)
            continue
        schema = deepcopy(schema)
        schema["function"]["parameters"]["properties"][SCENE_ROUTE_FIELD] = dict(_FIELD_SCHEMA)
        result.append(schema)
    return result


__all__ = ["GUARDED_TOOLS", "SCENE_ROUTES", "SCENE_ROUTE_FIELD", "adds_mesh", "advertise", "check"]

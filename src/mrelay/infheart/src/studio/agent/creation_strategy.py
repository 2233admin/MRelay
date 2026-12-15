"""How the Agent makes objects: the five creation methods and the order "auto" follows.

A conversation's creation method (``Session.creation_mode``, "" for the settings default) picks one of:

* ``auto``: each object by itself, the first route that fits (named route, editing and layout in the scene, exact
  parts in Forma, shapes from generation, heavy computation in a background Blender, else the scene);
* ``generate``: everything generation can make is generated;
* ``live``: built in the scene in front of the user (scene tools and Python), the old "manual";
* ``blender``: modeling runs in a background Blender and lands where its placeholder stands;
* ``forma``: modeling runs in the local Forma engine.

The system message for the method only names the routes this host and conversation offer (``forma_ready``,
``blender_ready``, ``generate_ready``). Demo never changes the route: a background route keeps its placeholder, which
the user watches. ``background_route`` tells other prompts (a squad's heroes) and the route guard which background
route a conversation models with. This module does not import bpy.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

CREATION_MODES = ("auto", "generate", "live", "blender", "forma")
DEFAULT_CREATION_MODE = "auto"
# Settings and conversations saved before the five methods said "manual" for building in the scene.
_ALIASES = {"manual": "live"}

_DIRECT_TEXT = " When the user asks for direct text-to-3D, use generate_model in Text mode with the description."
_PLACEHOLDER = (
    " As soon as you know an object's size and route, call place_build_placeholder (when offered) so the user sees "
    "where it will stand, and pass its placeholder_id to the drafts or the background build."
)
_NAMED = "1. A route the user names (generate, Forma, background Blender, in the scene) is followed."
_LIVE_FIRST = (
    "2. Editing existing objects, placing and arranging, floors, walls, terrain and simple geometric shapes: build "
    "them in the scene with scene tools."
)
_FORMA = (
    "3. Exact dimensions, holes and cutouts, repeated parts and parts that fit together: model them in Forma "
    "(prepare_forma_model, then apply_forma_model)."
)
_GENERATE = (
    "4. Objects defined by their look (characters, creatures, plants, food, stylized props, furniture with a "
    "recognizable style): generate them with create_3d_assets, which turns a reference image into a model and "
    "places it at the size you give, several per call."
)
_BLENDER = (
    "5. Heavy computation (geometry nodes, hundreds of instances, dense boolean meshes): run it in a background "
    "Blender with build_in_background_blender; the result lands in one Undo step."
)
_REST = "6. Anything else: build it in the scene."
_GROUP = (
    " An object made of several parts lands as one model group: make the parts, then join them with "
    "apply_scene_changes group (object = the object's name). Never parent parts to an empty you add yourself."
)


@dataclass
class HostRoutes:
    """Which local routes this host can run; the Agent service sets the checks when it starts (tests keep both off)."""

    forma: Callable[[], bool] = lambda: False
    blender: Callable[[], bool] = lambda: False
    # A conversation's creation method as its settings give it ("" when unknown).
    mode_of: Callable[[object], str] = lambda _session: ""


HOST = HostRoutes()


def normalize_mode(value: object) -> str:
    """A known creation method: "manual" reads as "live"; anything unknown is the default."""
    if isinstance(value, str):
        value = _ALIASES.get(value, value)
        if value in CREATION_MODES:
            return value
    return DEFAULT_CREATION_MODE


# Earlier name, kept for callers outside the Agent package.
normalize_creation_mode = normalize_mode


def available_modes(*, forma_ready: bool, blender_ready: bool) -> tuple[str, ...]:
    """The methods this host offers (the menu greys out the others)."""
    return tuple(mode for mode in CREATION_MODES
                 if (mode != "forma" or forma_ready) and (mode != "blender" or blender_ready))


def effective_mode(mode: str, *, forma_ready: bool, blender_ready: bool) -> str:
    """The method a conversation works with: a method this host cannot run falls back to the next local one."""
    mode = normalize_mode(mode)
    if mode == "forma" and not forma_ready:
        mode = "blender" if blender_ready else "live"
    if mode == "blender" and not blender_ready:
        mode = "live"
    return mode


def background_route(session: object) -> str:
    """"forma" or "blender" when ``session`` models new objects in the background and this host can run that route;
    "" otherwise (built in the scene, generated, or automatic)."""
    try:
        mode = effective_mode(HOST.mode_of(session), forma_ready=HOST.forma(), blender_ready=HOST.blender())
    except Exception:  # noqa: BLE001 - a host check must never break a prompt or a tool call
        return ""
    return mode if mode in {"forma", "blender"} else ""


def route_rule(route: str) -> str:
    """How a hero or a demo models new objects on a background route; "" for none."""
    if route == "forma":
        return ("Model every new object in Forma (prepare_forma_model, then apply_forma_model); its placeholder shows "
                "the work. Use the scene tools only to arrange, edit and give materials, and for floors, walls and "
                "terrain.")
    if route == "blender":
        return ("Model every new object with build_in_background_blender; its placeholder shows the work. Use the "
                "scene tools only to arrange, edit and give materials, and for floors, walls and terrain.")
    return ""


def _auto(forma_ready: bool, blender_ready: bool, generate_ready: bool) -> str:
    steps = [_NAMED, _LIVE_FIRST]
    if forma_ready:
        steps.append(_FORMA)
    if generate_ready:
        steps.append(_GENERATE)
    if blender_ready:
        steps.append(_BLENDER)
    steps.append(_REST)
    fallbacks = ["When generation is unavailable or would cost more than the user allowed, take the next route."]
    if not forma_ready:
        fallbacks.append("Exact parts go to " + ("a background Blender." if blender_ready else "the scene."))
    elif blender_ready:
        fallbacks.append("When Forma cannot model a part, use a background Blender, then the scene.")
    fallbacks.append("When two routes give a similar result, prefer the local one.")
    return ("Creation method: automatic. Decide for each object on its own and take the first route that fits:\n"
            + "\n".join(steps) + "\n" + " ".join(fallbacks))


def creation_prompt(mode: str, *, forma_ready: bool = False, blender_ready: bool = False,
                    generate_ready: bool = True, demo: bool = False) -> str:
    """The system message for a conversation's creation method; "" for an unknown method."""
    if not isinstance(mode, str) or _ALIASES.get(mode, mode) not in CREATION_MODES:
        return ""
    mode = effective_mode(mode, forma_ready=forma_ready, blender_ready=blender_ready)
    placeholder = _PLACEHOLDER if forma_ready or blender_ready else ""
    if mode == "auto":
        return _auto(forma_ready, blender_ready, generate_ready) + placeholder + _GROUP + _DIRECT_TEXT
    if mode == "generate":
        local = ("Model by hand when the user asks for it or generation is unavailable"
                 + (", with Forma for exact parts." if forma_ready else "."))
        return ("Creation method: prefer AI generation. Create every object that generation can make with "
                "create_3d_assets, simple ones included; build only layout, floors, walls and terrain directly. "
                + local + _GROUP + _DIRECT_TEXT)
    if mode == "forma":
        rest = (" Heavy computation Forma cannot express goes to a background Blender." if blender_ready else "")
        return ("Creation method: Forma in the background. Model every new object in Forma (prepare_forma_model, "
                "then apply_forma_model), recognizable shapes such as vehicles and furniture included; arrange, "
                "edit and build floors and walls in the scene. Use generation only when the user names it." + rest
                + placeholder + _GROUP + _DIRECT_TEXT)
    if mode == "blender":
        return ("Creation method: Blender in the background. Model every new object with a Python script run by "
                "build_in_background_blender: it builds in a separate Blender while the user keeps working, and "
                "the result lands where its placeholder stands in one Undo step. Arrange, edit and build floors "
                "and walls in the scene. Use generation only when the user names it." + placeholder + _GROUP
                + _DIRECT_TEXT)
    demo_note = " Demo is playing: work step by step so each change can be watched." if demo else ""
    return ("Creation method: build in the scene. Build objects with scene tools and Python in front of the user; "
            "use image, video and 3D generation only when the user explicitly asks for them." + demo_note
            + _GROUP + _DIRECT_TEXT)


FORMA_TOOL_NOTE = (
    "Forma tools: load the forma-modeling Skill before the first draft. Send every independent draft in one "
    "prepare_forma_model call (up to 8 in items) and land verified drafts together with apply_forma_model (up to "
    "16 in items, one Undo step). A draft with a slot_id works in millimetres and starts with that slot's sizes: "
    "build to slot_sx, slot_sy and slot_sz and to the ref_ sizes of the slots it fits to, and check fits with "
    "clearance(). An explicit request to use Forma keeps the task on the local Forma route."
)


__all__ = ["CREATION_MODES", "DEFAULT_CREATION_MODE", "FORMA_TOOL_NOTE", "HOST", "HostRoutes", "available_modes",
           "background_route", "creation_prompt", "route_rule",
           "effective_mode", "normalize_creation_mode", "normalize_mode"]

"""Structured reference-scene tools dispatched by the existing main-thread runner."""
from __future__ import annotations

import json

from ....refinement import scene_build
from ....refinement.image_scene import MAX_ROUTE_REASON, ROUTES, list_scene_slots, update_slot
from .spec import (
    INSPECT_ACTION, SCENE_EDIT_ACTION, ToolContext, ToolOutcome, ToolSpec, integer_param, object_schema, string_param,
)
from .json_types import JsonObject

CREATE_ACTION = "blender.scene.create"
ROUTES_TOOL = "edit_scene_slot_routes"
_MAX_ROUTE_CHANGES = 64


def _slot_summary(slot):
    # Source paths and full source_locations stay in the blend-owned record.
    # Repeating them for every slot can exceed the Provider text cap and break
    # JSON, including the trusted scene-ID response used by session tool scope.
    summary = {key: slot.get(key) for key in (
        "slot_id", "object_id", "key", "name", "source_region", "support_slot_id",
        "refinement_priority", "refinement_reason")}
    build = slot.get("build") if isinstance(slot.get("build"), dict) else {}
    summary.update(route=slot.get("route", ""), route_reason=slot.get("route_reason", ""),
                   same_as=slot.get("same_as_slot_id", ""), fit_to=slot.get("fit_to_slot_ids", []),
                   build_state=build.get("state", ""))
    return summary


def _page(slots, offset=0, limit=20):
    page = []
    for slot in slots[offset:offset + limit]:
        candidate = [*page, _slot_summary(slot)]
        if len(json.dumps(candidate, ensure_ascii=False)) > 20_000:
            break
        page = candidate
    return {"slots": page, "slot_count": len(slots),
            "next_offset": offset + len(page) if offset + len(page) < len(slots) else None}


def create_scene_from_reference(args, _context):
    from ....refinement.image_scene import create_scene
    try:
        result = create_scene(str(args["request_id"]), args["plan"])
        return ToolOutcome(data={**{key: result[key] for key in ("scene_id", "scene_name", "request_id", "already_created")},
            **_page(result["slots"]), "recommended": [_slot_summary(item) for item in result.get("recommended", ())]})
    except (OSError, ValueError, RuntimeError) as exc:
        return ToolOutcome.error(str(exc))


def inspect_scene_refinement_slots(args, _context):
    from ....refinement.image_scene import list_scene_slots, recommended_slots
    try:
        slots = list_scene_slots(str(args["scene_id"]))
        return ToolOutcome(data={**_page(slots, int(args.get("offset", 0)), int(args.get("limit", 20))),
                                 "recommended": [_slot_summary(item) for item in recommended_slots(slots)],
                                 "generation_submitted": False})
    except (ValueError, RuntimeError) as exc:
        return ToolOutcome.error(str(exc))


def edit_scene_slot_routes(args: JsonObject, _context: ToolContext) -> ToolOutcome:
    """Change how slots are made before the build starts (or after it ended); copies follow their original."""
    scene_id = str(args["scene_id"])
    running = scene_build.BUILDS.for_scene(scene_id)
    if running is not None and running.running:
        return ToolOutcome.error("The scene build is running; change routes after it ends or stop it first.")
    try:
        slots = {slot["slot_id"]: slot for slot in list_scene_slots(scene_id)}
    except (ValueError, RuntimeError) as exc:
        return ToolOutcome.error(str(exc))
    changes = args.get("changes")
    if not isinstance(changes, list) or not 1 <= len(changes) <= _MAX_ROUTE_CHANGES:
        return ToolOutcome.error(f"changes must list 1 to {_MAX_ROUTE_CHANGES} slots")
    checked = []
    for change in changes:
        slot = slots.get(str(change.get("slot_id", "")))
        route = str(change.get("route", ""))
        reason = str(change.get("reason", "")).strip()
        if slot is None:
            return ToolOutcome.error(f"Unknown slot in this scene: {change.get('slot_id')}")
        if route not in ROUTES:
            return ToolOutcome.error(f"Route must be one of {', '.join(ROUTES)}")
        if len(reason) > MAX_ROUTE_REASON:
            return ToolOutcome.error(f"Route reason must be at most {MAX_ROUTE_REASON} characters")
        if slot.get("same_as_slot_id"):
            return ToolOutcome.error(f"{slot.get('name')} copies another object and follows its route; change that "
                                     "object instead.")
        checked.append((slot, route, reason))
    changed = []
    for slot, route, reason in checked:
        updated = update_slot(slot["slot_id"], {"route": route, "route_reason": reason, "route_code": ""})
        changed.append(_slot_summary(updated))
    return ToolOutcome(data={"scene_id": scene_id, "changed": changed})


def _vector(description, count=3, minimum=-10000, maximum=10000):
    return {"type": "array", "description": description, "minItems": count, "maxItems": count,
            "items": {"type": "number", "minimum": minimum, "maximum": maximum}}


_PART = object_schema({
    "primitive": string_param("Editable primitive shape", enum=("cube", "sphere", "cylinder", "cone")),
    "location": _vector("Local center relative to the object root in meters"),
    "rotation": _vector("Local XYZ Euler rotation in degrees", minimum=-360, maximum=360),
    "dimensions": _vector("Local bounding dimensions in meters", minimum=.001),
    "color": _vector("sRGB base color", minimum=0, maximum=1),
}, required=("primitive", "location", "dimensions"))

_OBJECT = object_schema({
    "key": string_param("Unique stable ASCII object key, e.g. sofa_1; do not reuse names as identity"),
    "name": string_param("Human-readable object name"),
    "location": _vector("World root center in meters, Z up"),
    "rotation": _vector("World XYZ Euler rotation in degrees", minimum=-360, maximum=360),
    "parts": {"type": "array", "description": "Primitive parts forming one recognizable editable object",
              "minItems": 1, "maxItems": 256, "items": _PART},
    "source_region": _vector("Original image normalized [left, top, right, bottom], top-left origin", 4, 0, 1),
    "support_key": string_param("Key of the support object, e.g. table for a cup; empty for none"),
    "refinement_priority": {"type": "integer", "description": "0=structure/no recommendation; 1..3=key asset importance",
                            "minimum": 0, "maximum": 3},
    "refinement_reason": string_param("Short reason why this object benefits from high-detail generation"),
    "route": string_param("How the scene build makes it: forma (exact parts), generate (from its crop, costs "
                          "credits), blender (heavy computation in a background Blender), keep (blockout stays); "
                          "omit to follow the conversation's creation method", enum=ROUTES),
    "route_reason": string_param(f"One short reason for the route (at most {MAX_ROUTE_REASON} characters)"),
    "same_as": string_param("Key of an identical object built once; this one lands as a linked copy of it"),
    "fit_to": {"type": "array", "description": "Forma only: keys of up to 4 objects whose real size this one fits "
               "(a display case over a cake)", "maxItems": 4, "items": {"type": "string"}},
}, required=("key", "name", "location", "parts", "source_region"))

_CAMERA = object_schema({
    "location": _vector("World camera position"), "target": _vector("World look-at target"),
    "lens": {"type": "number", "description": "Focal length in mm", "minimum": 10, "maximum": 200},
    "type": string_param("Projection type", enum=("PERSP", "ORTHO")),
    "ortho_scale": {"type": "number", "description": "Orthographic vertical scale", "minimum": .01, "maximum": 10000},
    "resolution": _vector("Output [width, height]; match source aspect ratio", 2, 64, 4096),
}, required=("location", "target"))

_LIGHT = object_schema({
    "location": _vector("World area-light position"), "target": _vector("World look-at target"),
    "energy": {"type": "number", "description": "Area light power in watts", "minimum": 0, "maximum": 100000},
    "size": {"type": "number", "description": "Area light size in meters", "minimum": .01, "maximum": 1000},
    "color": _vector("RGB light color", minimum=0, maximum=1),
}, required=("location", "target"))

_PLAN = object_schema({
    "name": string_param("New associated space name"),
    "objects": {"type": "array", "description": "1–64 stable object slots; at most 256 parts in the whole scene",
                "minItems": 1, "maxItems": 64, "items": _OBJECT},
    "camera": dict(_CAMERA, description="Reference-composition camera"),
    "lights": {"type": "array", "description": "1–8 area lights", "minItems": 1, "maxItems": 8, "items": _LIGHT},
    "world_color": _vector("Ambient RGB world color", minimum=0, maximum=1),
}, required=("name", "objects", "camera"))

SPECS = (
    ToolSpec(name="create_scene_from_reference",
        description="Build an editable scene from a frozen image-board request ID and a structured scene plan. "
                    "Creates a NEW associated Blender Scene with persistent object slots, source regions, camera and lights. "
                    "Z up, meters, rotations in degrees. Preserves source geometry and selection. Atomic rollback on failure; "
                    "retrying the same successful request returns its existing scene. Does not submit paid generation or "
                    "switch the current scene. Requires a request ID prepared by InfHeartOS Image to scene UI.",
        parameters=object_schema({
            "request_id": string_param("Frozen request ID supplied by the user's Image to scene action"),
            "plan": dict(_PLAN, description="Bounded scene decomposition with normalized source-image regions"),
        }, required=("request_id", "plan")),
        action=CREATE_ACTION, handler=create_scene_from_reference, timeout_seconds=60,
        approval_title="Create associated scene"),
    ToolSpec(name="inspect_scene_refinement_slots",
        description="Read persistent object slots and up to three key-asset recommendations in an associated scene. "
                    "Returns original image regions, support relationships and provenance. Does not generate models.",
        parameters=object_schema({"scene_id": string_param("Stable Scene UUID returned by create_scene_from_reference"),
            "offset": integer_param("First slot offset; use returned next_offset for the next page", minimum=0, maximum=64, default=0),
            "limit": integer_param("Maximum slots in this page", minimum=1, maximum=20, default=20)},
                                 required=("scene_id",)),
        action=INSPECT_ACTION, handler=inspect_scene_refinement_slots,
        approval_title="Inspect scene refinement slots"),
    ToolSpec(name=ROUTES_TOOL,
        description="Change how slots of an associated scene are made before start_scene_build: forma, generate, "
                    "blender or keep, each with a short reason. Copies (same_as) follow the object they copy. "
                    "Refused while the scene build runs.",
        parameters=object_schema({
            "scene_id": string_param("Stable Scene UUID returned by create_scene_from_reference"),
            "changes": {"type": "array", "description": "Slots to change", "minItems": 1,
                        "maxItems": _MAX_ROUTE_CHANGES, "items": object_schema({
                            "slot_id": string_param("Slot ID from inspect_scene_refinement_slots"),
                            "route": string_param("New route", enum=ROUTES),
                            "reason": string_param(f"Short reason (at most {MAX_ROUTE_REASON} characters)"),
                        }, required=("slot_id", "route"))},
        }, required=("scene_id", "changes")),
        action=SCENE_EDIT_ACTION, handler=edit_scene_slot_routes,
        approval_title="Change scene slot routes"),
)

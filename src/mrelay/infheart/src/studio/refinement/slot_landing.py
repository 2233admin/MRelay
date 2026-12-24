"""Land a scene build's results as versions of their slots (runs inside ``bas.agent_data_changes``).

``execute_slot_version`` stages a result file (or linked copies of another slot's version) as a new version of the
slot, shows it in the blockout's place and records it on the slot. Then it does what that landing changes for the
others (``scene_build.py``): the slot settles onto the slot under it, the slots standing on it settle onto it, its
copies (``same_as``) land as linked copies, and the Forma slots fitted to it run their script again when its real
size moved theirs by more than REBUILD_SHARE. ``execute_scene_build_revert`` puts every slot of a build back to its
blockout in one Undo step ("撤销整景").
"""

from __future__ import annotations

import tempfile
import threading
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from ...logger import logger
from ..agent.tools.blender_scene.json_types import JsonObject
from ..assets.paths import app_temp_dir
from ..core.generation_placeholders import PLACEHOLDERS
from . import scene_build
from .scene_build import BUILDS, MAX_REBUILDS, BuildSlot, SceneBuild

if TYPE_CHECKING:
    from bpy.types import Context

# Scripts kept with a version (for "rebuild at the real size") are cut at this length.
_SCRIPT_CHARS = 20000


def _context_for(context: Context, scene):
    """``context`` itself, or a copy whose scene is the slot's (a landing may arrive while another space shows)."""
    import bpy
    if context.scene == scene:
        return None
    return bpy.context.temp_override(scene=scene, view_layer=scene.view_layers[0])


def execute_slot_version(context: Context, payload: JsonObject) -> JsonObject:
    import bpy
    from . import image_scene, versions
    slot_id = str(payload["slot_id"])
    if context.mode != "OBJECT":
        raise ValueError("Switch Blender to Object Mode before a scene slot lands.")
    root, record, scene = image_scene.resolve_slot(slot_id)
    route = str(payload["route"])
    override = _context_for(context, scene)
    if override is not None:
        with override:
            return _land(bpy.context, payload, slot_id, root, record, route)
    return _land(context, payload, slot_id, root, record, route)


def _land(context: Context, payload: JsonObject, slot_id: str, root, record: dict, route: str) -> JsonObject:
    from . import image_scene, versions
    target = versions.capture_target(context, [root], allow_shown=True)
    target["source_locations"] = record.get("source_locations", [])
    target["task_id"] = str(payload.get("draft_id", ""))
    script = str(payload.get("script", ""))[:_SCRIPT_CHARS]
    refs = payload.get("refs") if isinstance(payload.get("refs"), dict) else {}
    extra = {"route": route, "slot_id": slot_id, "forma_draft_id": str(payload.get("draft_id", "")),
             "source_text": script, "writer": str(payload.get("writer", "")), "refs": refs,
             "rebuilt": bool(payload.get("rebuilt"))}
    version_id = versions.stage_result(context, target, str(payload.get("path", "")), mode="preview",
                                       fit=str(payload.get("fit", "exact")), normalize=bool(payload.get("normalize")),
                                       link_from=str(payload.get("link_from", "")), extra=extra)
    staged = versions.snapshot(version_id)
    objects = scene_build._record_objects(staged)
    meshes = [obj for obj in objects if obj.type == "MESH"]
    bounds = scene_build.measured_box(meshes, versions._frame(root))
    build_state = {"state": "landed", "version_id": version_id, "draft_id": str(payload.get("draft_id", "")),
                   "writer": str(payload.get("writer", "")), "route": route}
    image_scene.update_slot(slot_id, {"status": "built", "measured_bounds": bounds, "build": build_state})
    _build, before = BUILDS.of_slot(slot_id)
    changes: dict[str, object] = {"state": "landed", "version_id": version_id,
                                  "draft_id": str(payload.get("draft_id", ""))}
    if route == "forma" and script:
        changes.update(script=script, refs={key: list(value) for key, value in refs.items()})
    if payload.get("rebuilt") and before is not None:
        changes.update(rebuilt=before.rebuilt + 1, note="rebuilt")
    slot = BUILDS.update(slot_id, **changes)
    placeholder = str(payload.get("placeholder_id", "")) or (before.placeholder_id if before else "")
    if placeholder:
        PLACEHOLDERS.set_build_status(placeholder, "landed")
        PLACEHOLDERS.landed(placeholder, tuple(obj.name for obj in objects))
    if slot is not None:
        _follow_up(slot)
    return {"applied": 1, "slot_id": slot_id, "version_id": version_id, "name": root.name,
            "objects": [obj.name for obj in objects], "bounds_m": bounds}


def _follow_up(slot: BuildSlot) -> None:
    """What this landing changes for the other slots of its build (main thread, same wave)."""
    build, _slot = BUILDS.of_slot(slot.slot_id)
    if build is None:
        return
    try:
        scene_build.reseat(slot.slot_id)
        for other in tuple(build.slots.values()):
            if other.support == slot.slot_id and other.state == "landed":
                scene_build.reseat(other.slot_id)
    except (ValueError, RuntimeError, ReferenceError):
        logger.exception("A scene slot could not settle onto its support")
    if not slot.same_as:
        for copy in tuple(build.slots.values()):
            if copy.same_as == slot.slot_id and not copy.done:
                _land_copy(build, slot, copy)
    fitted = [other for other in build.slots.values()
              if other.route == "forma" and other.state == "landed" and other.script
              and (slot.slot_id in other.fit_to or other.slot_id == slot.slot_id and other.fit_to)]
    for other in fitted:
        if other.rebuilt >= MAX_REBUILDS:
            continue
        try:
            current = scene_build.current_refs(other)
        except (ValueError, RuntimeError):
            continue
        if scene_build.refs_moved(other.refs, current):
            _rebuild(build, other, current)


def _guard():
    from ..agent import project_context
    return project_context.capture_guard()


def _land_copy(build: SceneBuild, original: BuildSlot, copy: BuildSlot) -> None:
    """A copy of ``original`` lands as linked copies of its version (they share its meshes)."""
    from ..agent.tools.landing_queue import LANDINGS
    payload = scene_build.version_payload(copy.slot_id, route=original.route, path="", name=copy.name,
                                          writer=original.writer, link_from=original.version_id)
    BUILDS.update(copy.slot_id, state="landing")
    LANDINGS.enqueue("slot_version", payload, owner=build.session_id, on_done=_failed_note(copy), valid=_guard())


def _failed_note(slot: BuildSlot):
    def done(ticket) -> None:
        if ticket.ok:
            return
        BUILDS.update(slot.slot_id, state="failed", note=(ticket.error or "")[:160])
        if slot.placeholder_id:
            PLACEHOLDERS.set_build_status(slot.placeholder_id, "dead", note=(ticket.error or "")[:160])
    return done


def _rebuild(build: SceneBuild, slot: BuildSlot, refs: dict[str, list[float]]) -> None:
    """Run a fitted slot's landed script again with the new sizes of the slots it fits to; it lands as a new
    version when Forma succeeds ("rebuilt at the real size"), else the slot asks for the Agent's fix."""
    from ..agent import forma_runtime
    from ..agent.tools.landing_queue import LANDINGS
    header, _dims = scene_build._header_for(slot, refs)
    folder = tempfile.TemporaryDirectory(dir=_forma_folder(), ignore_cleanup_errors=True)
    guard = _guard()
    try:
        job = forma_runtime.submit(header + slot.script, Path(folder.name), build.cancel, guard,
                                   owner=build.session_id, label=slot.name)
    except forma_runtime.FormaError:
        folder.cleanup()
        BUILDS.update(slot.slot_id, note="rebuild_failed")
        return
    BUILDS.update(slot.slot_id, note="rebuilding")

    def wait() -> None:
        try:
            evaluation = job.result()
        except forma_runtime.FormaError as exc:
            logger.info("A fitted scene slot could not be rebuilt at the real size: %s", exc)
            BUILDS.update(slot.slot_id, note="rebuild_failed")
            folder.cleanup()
            return
        scale = forma_runtime.METERS_PER_UNIT[evaluation.unit]
        bounds = [[min(part.minimum[axis] for part in evaluation.parts) * scale for axis in range(3)],
                  [max(part.maximum[axis] for part in evaluation.parts) * scale for axis in range(3)]]
        payload = scene_build.version_payload(slot.slot_id, route="forma", path=str(evaluation.glb), name=slot.name,
                                              writer=slot.writer, script=slot.script,
                                              draft_id="rebuild-" + uuid4().hex[:12], refs=refs, bounds_m=bounds,
                                              rebuilt=True)

        def landed(ticket) -> None:
            folder.cleanup()
            if not ticket.ok:
                BUILDS.update(slot.slot_id, note="rebuild_failed")

        LANDINGS.enqueue("slot_version", payload, owner=build.session_id, on_done=landed, valid=guard)

    threading.Thread(target=wait, name="InfHeartOSSlotRebuild", daemon=True).start()


def _forma_folder() -> Path:
    folder = app_temp_dir("forma")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def execute_scene_build_revert(context: Context, payload: JsonObject) -> JsonObject:
    """Every slot of a build back to its blockout (its versions stay, hidden); one Undo step."""
    from . import versions
    build = BUILDS.get(str(payload.get("build_id", "")))
    if build is None:
        raise ValueError("This scene build is no longer available.")
    reverted = 0
    for slot in tuple(build.slots.values()):
        if not slot.version_id:
            continue
        try:
            versions.set_version(context, slot.version_id, "original")
            reverted += 1
        except versions.RefinementError as exc:
            logger.info("A scene slot could not return to its blockout: %s", exc)
    BUILDS.reverted(build.id)
    _end_unfinished(build)
    return {"applied": reverted, "reverted": reverted}


def stop_build(build_id: str) -> bool:
    """Stop a running build (the HUD's Stop, or its conversation stopped): heroes and generation stop, landed
    slots stay, and the placeholders of the rest leave the scene quietly; False when it was not running."""
    if not BUILDS.stop(build_id):
        return False
    build = BUILDS.get(build_id)
    if build is not None:
        _end_unfinished(build)
    return True


def stop_session_builds(session_id: str) -> None:
    """The conversation stopped: its running builds stop."""
    for build in BUILDS.all():
        if build.session_id == session_id and build.running:
            stop_build(build.id)


def _end_unfinished(build: SceneBuild) -> None:
    for slot in tuple(build.slots.values()):
        if slot.placeholder_id and slot.state != "landed":
            PLACEHOLDERS.kept(slot.placeholder_id)


__all__ = ["execute_scene_build_revert", "execute_slot_version", "stop_build", "stop_session_builds"]

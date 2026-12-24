"""Tidy what an Agent run made, once the run ends: hand-made part holders become groups, stray origins come home.

A run notes where Blender's object counter stood when it started (``run_started``); an object whose ``session_uid``
is above that mark was made during the run. When the run ends (``run_finished``), on Blender's main thread:

* an Empty made in the run that holds two or more geometry parts and nothing else becomes a model group, as Ctrl+G
  would have made it (``transform_tool.object_group.adopt_group``);
* a mesh made in the run whose origin lies outside its own box (with a small margin) gets its origin at the box's
  centre, the mesh staying where it is. Origins on or inside the box (a hinge, a base) are kept, and so are meshes
  shared with other objects, animated or constrained ones, ones with children, ones with a modifier that measures from
  the origin, and anything inside an imported asset or a Forma assembly.

Everything the tidy changes is one Undo step, and the task journal records it for the replay. This module imports
bpy only inside its functions.
"""

from __future__ import annotations

import logging
import threading

try:
    from ...logger import logger
except ImportError:  # Loaded outside the add-on package (tests)
    logger = logging.getLogger(__name__)

# Modifiers that do not measure anything from the object's origin: moving the origin leaves their result as it was.
_ORIGIN_SAFE_MODIFIERS = frozenset({"BEVEL", "SUBSURF", "SOLIDIFY", "WEIGHTED_NORMAL", "TRIANGULATE", "EDGE_SPLIT",
                                    "DECIMATE", "WIREFRAME", "NORMAL_EDIT"})
_GEOMETRY = frozenset({"MESH", "CURVE", "SURFACE", "META", "FONT", "CURVES", "POINTCLOUD", "VOLUME", "GPENCIL",
                       "GREASEPENCIL"})
# An origin this close to the box (a share of the box's largest side, at least 1 cm) counts as on it.
_MARGIN_SHARE = .05
_MARGIN_MIN = .01

_marks: dict[str, int] = {}
_lock = threading.Lock()


def origin_outside(low: tuple[float, float, float], high: tuple[float, float, float]) -> bool:
    """Whether the local origin (0, 0, 0) lies outside the box ``low``–``high`` widened by the margin."""
    size = max(high[axis] - low[axis] for axis in range(3))
    margin = max(size * _MARGIN_SHARE, _MARGIN_MIN)
    return any(low[axis] - margin > 0. or high[axis] + margin < 0. for axis in range(3))


# What an imported asset's and a Forma assembly's roots carry (``utils/object_group.py``).
_IMPORT_MARKS = ("bas_asset_group", "forma_draft_id")


def _imported(obj) -> bool:
    node = obj
    while node is not None:
        if any(node.get(mark) for mark in _IMPORT_MARKS):
            return True
        node = node.parent
    return False


def _holder(obj) -> bool:
    """An Empty that only holds two or more geometry parts and is not a group yet."""
    from .tools.blender_scene.action_types import is_group

    if obj.type != "EMPTY" or obj.empty_display_type == "IMAGE" or is_group(obj) or obj.constraints:
        return False
    if obj.animation_data is not None and obj.animation_data.action is not None:
        return False
    parts = list(obj.children)
    return len(parts) >= 2 and all(part.type in _GEOMETRY for part in parts)


def _centre_origin(obj) -> bool:
    """Bring a stray origin to the centre of the mesh's box, the mesh staying where it is; False when kept."""
    from mathutils import Matrix, Vector

    mesh = obj.data
    if (obj.type != "MESH" or mesh is None or mesh.users != 1 or mesh.library is not None or obj.children
            or obj.constraints or not mesh.vertices
            or (obj.animation_data is not None and obj.animation_data.action is not None)
            or any(modifier.type not in _ORIGIN_SAFE_MODIFIERS for modifier in obj.modifiers)):
        return False
    points = [vertex.co for vertex in mesh.vertices]
    low = tuple(min(point[axis] for point in points) for axis in range(3))
    high = tuple(max(point[axis] for point in points) for axis in range(3))
    if not origin_outside(low, high):
        return False
    centre = Vector(tuple((low[axis] + high[axis]) * .5 for axis in range(3)))
    mesh.transform(Matrix.Translation(-centre), shape_keys=True)
    obj.matrix_world = obj.matrix_world @ Matrix.Translation(centre)
    mesh.update()
    return True


def tidy(mark: int) -> dict[str, list[str]]:
    """Main thread: tidy the objects made since ``mark``; the names it grouped and re-centred."""
    import bpy

    from ...transform_tool.object_group import adopt_group

    made = [obj for obj in bpy.data.objects if obj.session_uid > mark and obj.library is None]
    centred = [obj.name for obj in made if not _imported(obj) and _centre_origin(obj)]
    context = bpy.context
    if centred:
        context.view_layer.update()  # boxes read by the grouping below follow the moved origins
    grouped = []
    for obj in made:
        if _holder(obj) and not _imported(obj):
            adopt_group(context, obj)
            grouped.append(obj.name)
    if centred or grouped:
        context.view_layer.update()
        try:
            from ...i18n import _T

            bpy.ops.ed.undo_push(message=_T("Tidy new objects"))
        except RuntimeError:  # No window to push from (background); the changes stay in the run's last step.
            pass
        logger.info("Tidied an Agent run: grouped %s, re-centred %d origins", grouped, len(centred))
    return {"grouped": grouped, "centred": centred}


def _watermark() -> int:
    import bpy

    return max((obj.session_uid for obj in bpy.data.objects), default=0)


def _on_main(task) -> None:
    try:
        import bpy  # noqa: F401 - only Blender has a scene to tidy
    except ImportError:
        return
    if threading.current_thread() is threading.main_thread():
        task()
        return
    from ...timer import Timer

    Timer.put(task)


def run_started(session_id: str) -> None:
    """Note where the object counter stands as a top-level run starts."""

    def note() -> None:
        try:
            mark = _watermark()
        except Exception:  # noqa: BLE001 - tidying is a courtesy; a run never fails for it
            logger.exception("Could not note the object counter for a run")
            return
        with _lock:
            _marks[session_id] = mark

    _on_main(note)


def run_finished(session_id: str) -> None:
    """Tidy what the run made; nothing when its start was not noted."""

    def finish() -> None:
        with _lock:
            mark = _marks.pop(session_id, None)
        if mark is None:
            return
        try:
            done = tidy(mark)
        except Exception:  # noqa: BLE001
            logger.exception("Could not tidy the objects an Agent run made")
            return
        _journal(session_id, done)

    _on_main(finish)


def _journal(session_id: str, done: dict[str, list[str]]) -> None:
    """The whole-task replay shows the tidy: the groups it made, then the origins it brought home."""
    from .tools.blender_scene import journal_hooks

    for action, names in (("group", done.get("grouped", ())), ("origin", done.get("centred", ()))):
        if names:
            journal_hooks.record_step(session_id, "tidy", "", objects=tuple(names), action=action)


__all__ = ["origin_outside", "run_finished", "run_started", "tidy"]

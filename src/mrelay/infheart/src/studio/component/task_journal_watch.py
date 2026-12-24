"""The task journal's watcher on Blender's main thread: generations, background builds and the Agent's looks.

Each Studio TIMER tick reads the placeholders and the presence marks (cheap when nothing changed: the placeholders'
revision and the marks' ids) and journals what ``agent/visibility/journal_watch.py`` reports:

* a placeholder that appeared, passed a milestone, landed or failed (``generation`` / ``build``). A landed result's
  objects are written to a snapshot when the task has not touched them yet, so the replay shows them appear there;
* a finished screenshot or read (``observe``): the point it looked at (the objects' middle, or the view's centre
  for a screenshot of the 3D view) and the object names. No picture is kept.

Nothing here changes the scene.
"""
from __future__ import annotations

import bpy

from ..agent.tools.blender_scene import journal_hooks
from ..agent.visibility.journal import JOURNAL, Point3
from ..agent.visibility.journal_watch import LookEvent, MarkWatch, PlaceholderEvent, PlaceholderWatch
from ..agent.visibility.presence import PRESENCE
from ..core.generation_placeholders import PLACEHOLDERS
from ...logger import logger

_ERRORS = (AttributeError, ReferenceError, RuntimeError, TypeError, ValueError, KeyError, OSError)


def _view_centre(area_key: int, window_key: int) -> Point3 | None:
    """Where the 3D view a screenshot was taken of looks (its orbit centre)."""
    manager = bpy.context.window_manager
    if manager is None:
        return None
    for window in manager.windows:
        if window_key and window.as_pointer() != window_key:
            continue
        for area in window.screen.areas:
            if area.type != "VIEW_3D" or (area_key and area.as_pointer() != area_key):
                continue
            view = area.spaces.active.region_3d
            if view is not None:
                return tuple(view.view_location)
    return None


def _objects_centre(names: tuple[str, ...]) -> Point3 | None:
    centres = [point for point in (journal_hooks.object_center(name) for name in names[:16]) if point is not None]
    if not centres:
        return None
    return tuple(sum(point[axis] for point in centres) / len(centres) for axis in range(3))


class TaskJournalWatch:
    def __init__(self) -> None:
        self._placeholders = PlaceholderWatch()
        self._marks = MarkWatch()
        self._revision = -1
        self._last_mark = -1

    def tick(self) -> None:
        revision = PLACEHOLDERS.revision
        if revision != self._revision:
            self._revision = revision
            for event in self._placeholders.observe(PLACEHOLDERS.all()):
                self._record_placeholder(event)
        marks = PRESENCE.marks()
        newest = max((mark.id for mark in marks), default=-1)
        if marks and (newest != self._last_mark or any(not mark.running for mark in marks)):
            self._last_mark = newest
            for event in self._marks.observe(marks):
                self._record_look(event)

    @staticmethod
    def _record_placeholder(event: PlaceholderEvent) -> None:
        speaker = {"name": event.actor_name, "role_state_id": event.actor} if event.actor else {}
        details = dict(action=event.action, ref=event.ref, target=event.location, box=event.box, turn=event.turn,
                       value=event.status or event.route, progress=event.progress, ok=event.action != "failed")
        try:
            if event.action == "landed":
                names = tuple(name for name in event.objects if name in bpy.data.objects)
                fresh = JOURNAL.first_touch(event.session_id, names)
                if fresh:
                    journal_hooks.record_step(event.session_id, event.kind, event.name, actor=event.actor,
                                              speaker=speaker, created=names, **details)
                    return
                JOURNAL.record(event.session_id, event.kind, event.name, actor=event.actor, speaker=speaker,
                               subjects=names, **details)
                return
            JOURNAL.record(event.session_id, event.kind, event.name, actor=event.actor, speaker=speaker, **details)
        except _ERRORS:
            logger.exception("The journal could not record a generation")

    @staticmethod
    def _record_look(event: LookEvent) -> None:
        try:
            names = tuple(name for name in event.objects if name in bpy.data.objects)
            target = _objects_centre(names) if names else None
            if target is None and event.action == "screenshot":
                target = _view_centre(event.area_key, event.window_key)
            JOURNAL.record(event.session_id, "observe", "", action=event.action, subjects=names, target=target)
        except _ERRORS:
            logger.exception("The journal could not record a look")

    def forget(self) -> None:
        self._placeholders.forget()
        self._marks.forget()
        self._revision = -1
        self._last_mark = -1


JOURNAL_WATCH = TaskJournalWatch()

__all__ = ["JOURNAL_WATCH", "TaskJournalWatch"]

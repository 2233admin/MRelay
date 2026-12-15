"""Native undo boundary for structured Agent data edits (node graphs, keyframes, scene settings, collections, mesh operations).

One operator serves several tool families: ``kind`` selects the executor, the
JSON payload is the tool's already-normalized request. A batch that applied at
least one operation finishes (one undo step) even when a later operation
failed, so the user can revert the partial result with a single undo.

Landed results (``studio/agent/tools/landing_queue.py``) run the same operator
without an Undo step each, one per frame; ``bas.agent_landing_wave`` then
closes the wave as one Undo step.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from uuid import uuid4

import bpy

from ..i18n import OPS_TCTX, _T
from ..logger import logger
from ..studio.agent.tools.blender_scene.animation_tools import execute_keyframe_edits
from ..studio.agent.tools.blender_scene.background_import import execute_background_import
from ..studio.agent.tools.blender_scene.data_tools import execute_scene_data_edits
from ..studio.agent.tools.blender_scene.forma_import import execute_forma_import
from ..studio.agent.tools.blender_scene.json_types import JsonObject
from ..studio.agent.tools.blender_scene.mesh_tools import execute_mesh_edits
from ..studio.agent.tools.blender_scene.node_tools import execute_node_edits
from ..studio.agent.tools.blender_scene.scene_settings_tools import execute_scene_settings
from ..studio.refinement.slot_landing import execute_scene_build_revert, execute_slot_version


Executor = Callable[[bpy.types.Context, JsonObject], JsonObject]

_EXECUTORS: dict[str, Executor] = {
    "node_graph": execute_node_edits,
    "keyframes": execute_keyframe_edits,
    "scene_settings": execute_scene_settings,
    "scene_data": execute_scene_data_edits,
    "mesh_ops": execute_mesh_edits,
    "forma_import": execute_forma_import,
    "background_build": execute_background_import,
    "slot_version": execute_slot_version,
    "scene_build_revert": execute_scene_build_revert,
}
_RESULTS: dict[str, JsonObject | Exception | None] = {}


class BAS_OT_agent_data_changes(bpy.types.Operator):
    bl_idname = "bas.agent_data_changes"
    bl_label = "Apply Agent Data Changes"
    bl_description = "Apply one batch of structured Agent data edits"
    bl_translation_context = OPS_TCTX
    bl_options = {"UNDO", "INTERNAL"}

    kind: bpy.props.StringProperty(options={"HIDDEN"})
    payload_json: bpy.props.StringProperty(options={"HIDDEN"})
    request_token: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, context: bpy.types.Context) -> set[str]:
        executor = _EXECUTORS.get(self.kind)
        try:
            if executor is None:
                raise ValueError(f"Unknown Agent data edit kind: {self.kind!r}")
            result = executor(context, json.loads(self.payload_json))
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = result
            # 全部失败不留 Undo 步骤; 部分应用保留, 让用户能一键撤销。
            return {"FINISHED"} if result.get("applied") else {"CANCELLED"}
        except Exception as exc:
            if self.request_token in _RESULTS:
                _RESULTS[self.request_token] = exc
            logger.exception("Agent data transaction failed")
            self.report({"ERROR"}, _T(str(exc)))
            return {"CANCELLED"}


class BAS_OT_agent_landing_wave(bpy.types.Operator):
    bl_idname = "bas.agent_landing_wave"
    bl_label = "InfHeartOS · Land Results"
    bl_description = "Keep the Agent results that just landed together as one Undo step"
    bl_translation_context = OPS_TCTX
    bl_options = {"UNDO", "INTERNAL"}

    count: bpy.props.IntProperty(min=0, options={"HIDDEN", "SKIP_SAVE"})

    def execute(self, _context: bpy.types.Context) -> set[str]:
        # The landed items are already in the file; finishing pushes the one Undo step that holds them.
        return {"FINISHED"} if self.count > 0 else {"CANCELLED"}


def run_agent_data_action(kind: str, payload: JsonObject, *, undo: bool = True) -> JsonObject:
    """Execute a normalized request and return the operator-owned result.

    ``undo=False`` runs it without an Undo step of its own: a landing wave pushes one for all its items.
    """
    token = uuid4().hex
    _RESULTS[token] = None
    try:
        try:
            bpy.ops.bas.agent_data_changes(
                "EXEC_DEFAULT",
                undo,
                kind=kind,
                payload_json=json.dumps(payload, ensure_ascii=False),
                request_token=token,
            )
        except RuntimeError:
            result = _RESULTS[token]
            if isinstance(result, Exception):
                raise result
            raise
        result = _RESULTS[token]
        if isinstance(result, Exception):
            raise result
        if result is None:
            raise RuntimeError("The Agent data changes could not be completed")
        return result
    finally:
        _RESULTS.pop(token, None)


classes = (BAS_OT_agent_data_changes, BAS_OT_agent_landing_wave)


__all__ = [
    "BAS_OT_agent_data_changes",
    "BAS_OT_agent_landing_wave",
    "classes",
    "run_agent_data_action",
]

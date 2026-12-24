"""Object context menu entry that turns an automatic biped rig into a Rigify rig."""
from __future__ import annotations

import bpy

from ..i18n import OPS_TCTX, _T
from ..logger import logger
from ..studio.core.exception import TranslatableParameterValidationException
from ..studio.scene_actions.rigify_convert import convert_to_rigify, tripo_biped_armature


def _target(context: bpy.types.Context) -> bpy.types.Object | None:
    """The automatic biped rig behind the active or selected objects: the armature or a mesh bound to it."""
    objects = dict.fromkeys(obj for obj in (context.active_object, *context.selected_objects) if obj is not None)
    return tripo_biped_armature(objects)


class BAS_OT_convert_to_rigify(bpy.types.Operator):
    """Replace the automatic rig with a Rigify control rig"""
    bl_idname = "bas.convert_to_rigify"
    bl_label = "Convert to Rigify"
    bl_translation_context = OPS_TCTX
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context: bpy.types.Context) -> bool:
        return context.mode == "OBJECT" and _target(context) is not None

    def execute(self, context: bpy.types.Context) -> set[str]:
        armature = _target(context)
        if armature is None:
            self.report({"ERROR"}, _T("Select a biped rig from automatic rigging"))
            return {"CANCELLED"}
        try:
            convert_to_rigify(context, armature)
        except TranslatableParameterValidationException as error:
            self.report({"ERROR"}, error.format_message(_T))
            return {"CANCELLED"}
        except (RuntimeError, ReferenceError, ValueError, KeyError):
            logger.exception("Convert to Rigify failed")
            self.report({"ERROR"}, _T("Could not convert to a Rigify rig"))
            return {"CANCELLED"}
        self.report({"INFO"}, _T("Converted to a Rigify rig"))
        return {"FINISHED"}


classes = (BAS_OT_convert_to_rigify,)

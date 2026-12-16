# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/align_object/to_align.py
# MRelay 2026-12-14: ported selection, controls, display and module names for the native workspace.
from mathutils import Vector

from .measure import MeasureObjects
from .math_matrix import location_to_matrix
from ..utils.object_group import selection_units


class ToAlign:
    def align_to_align(self, context):
        dep = context.evaluated_depsgraph_get()
        dep_objs = [obj.evaluated_get(dep) for obj in selection_units(context.selected_objects)]
        measures = MeasureObjects(dep_objs)

        to_loc = ToAlign.__mix_mcm_loc__(self, [measures.min, measures.center, measures.max])
        to_mat = location_to_matrix(to_loc)
        for m in measures:
            obj = m.__object__
            from_loc = ToAlign.__mix_mcm_loc__(self, [m.min, m.center, m.max])

            tran_loc = ToAlign.__mix_two_loc__(self, from_loc, to_loc)
            tran_mat = location_to_matrix(tran_loc).inverted()
            context.view_layer.update()
            mat = tran_mat @ to_mat
            context.scene.objects[m.name].matrix_world = (
                mat @ context.scene.objects[m.name].matrix_world
            )
            context.view_layer.update()

    def __mix_mcm_loc__(self, loc_items):
        items = ["MIN", "CENTER", "MAX"]
        x = items.index(self.align_x_method)
        y = items.index(self.align_y_method)
        z = items.index(self.align_z_method)
        return Vector(
            (
                loc_items[x].x,
                loc_items[y].y,
                loc_items[z].z,
            )
        )

    def __mix_two_loc__(self, a, b):
        x = "X" in self.align_location_axis
        y = "Y" in self.align_location_axis
        z = "Z" in self.align_location_axis
        return Vector(
            (
                a.x if x else b.x,
                a.y if y else b.y,
                a.z if z else b.z,
            )
        )

# SPDX-License-Identifier: GPL-3.0-only
# Tripo InfHeartOS src/align_object/to_distribution.py
# MRelay 2026-12-14: ported selection, controls, display and module names for the native workspace.
"""等距分布（自 MP7 object_ways/to_distribution）。"""
import bpy
from mathutils import Vector

from .measure import MeasureObjects
from .math_matrix import location_to_matrix, rotation_to_matrix, scale_to_matrix
from ..utils.object_group import containing_unit, selection_units


class ToDistribution:
    @staticmethod
    def active_distribution_index(items, context) -> int:
        names = [i.name for i in items]
        active = containing_unit(selection_units(context.selected_objects), context.active_object)
        if active is not None and active.name in names:
            active_name = active.name
        else:
            active_name = names[0]
        return names.index(active_name)

    def align_to_distribution(self, context):
        dep = context.evaluated_depsgraph_get()
        dep_objs = [obj.evaluated_get(dep) for obj in selection_units(context.selected_objects)]
        measures = MeasureObjects(dep_objs)

        if len(dep_objs) < 2:
            return

        offset = measures.min.copy()

        items = measures.sort_by_axis(int(self.distribution_sorted_axis))

        if self.distribution_mode == "FIXED":
            for item in items:
                obj = item.__object__
                rot = rotation_to_matrix(obj.rotation_euler)
                sca = scale_to_matrix(obj.scale)

                loc = location_to_matrix(
                    ToDistribution.__mix_two_loc__(self, offset - item.min_bound_box_point, obj.location)
                )

                context.view_layer.update()
                context.scene.objects[item.name].matrix_world = loc @ rot @ sca
                context.view_layer.update()

                offset += measures.fixed_offset + item.dimensions
        elif self.distribution_mode == "ADJUSTMENT":
            dav = self.distribution_adjustment_value
            dv = Vector((dav, dav, dav))

            active_index = ToDistribution.active_distribution_index(items, context)
            active = items[active_index]

            for orientation, offset_v, sub_items in (
                ("positive", active.max.copy(), items[active_index + 1 :]),
                ("negative", active.min.copy(), list(reversed(items[:active_index]))),
            ):
                is_negative = orientation == "negative"
                offset = offset_v
                for item in sub_items:
                    obj = item.__object__
                    rot = rotation_to_matrix(obj.rotation_euler)
                    sca = scale_to_matrix(obj.scale)

                    if is_negative:
                        loc_a = offset - dv - item.max_bound_box_point
                        offset = loc_a + item.min_bound_box_point
                    else:
                        loc_a = offset + dv - item.min_bound_box_point
                        offset = loc_a + item.max_bound_box_point
                    loc = location_to_matrix(ToDistribution.__mix_two_loc__(self, loc_a, obj.location))

                    context.view_layer.update()
                    context.scene.objects[item.name].matrix_world = loc @ rot @ sca
                    context.view_layer.update()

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

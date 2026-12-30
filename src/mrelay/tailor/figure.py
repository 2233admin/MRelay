# SPDX-License-Identifier: GPL-3.0-only
"""A woman or a man to dress, made by MPFB (MakeHuman for Blender) when the user has it installed.

MPFB is GPL-3.0-or-later and is not shipped here; the bodies it makes are CC0.
"""

from __future__ import annotations

from pathlib import Path

import bpy
import numpy as np

TARGETS = {"waist": "torso/measure-waist-circ", "hips": "hip/hip-scale-horiz"}


def _mpfb():
    try:
        from bl_ext.user_default import mpfb
        from bl_ext.user_default.mpfb.services.humanservice import HumanService
        from bl_ext.user_default.mpfb.services.targetservice import TargetService
    except ImportError:
        raise ValueError("没有启用 MPFB 插件：在 Blender 的扩展里搜 MPFB 安装") from None
    return Path(mpfb.__file__).parent / "data" / "targets", HumanService, TargetService


def make(
    name, woman=1.0, height=0.6, weight=0.42, muscle=0.5, proportions=1.0, bust=0.8, waist=-0.6, hips=0.25
):
    """A grown figure as a plain mesh named `name`, standing on the floor with her arms held off."""
    folder, humans, targets = _mpfb()
    looks = targets.get_default_macro_info_dict()
    looks.update(
        gender=1 - woman, age=0.5, height=height, weight=weight, muscle=muscle, proportions=proportions,
        cupsize=bust, firmness=0.9, race={"asian": 0.6, "caucasian": 0.4, "african": 0.0},
    )  # fmt: skip
    base = humans.create_human(
        mask_helpers=True, detailed_helpers=False, extra_vertex_groups=True, feet_on_ground=True,
        scale=0.1, macro_detail_dict=looks,
    )  # fmt: skip
    for value, target in ((waist, TARGETS["waist"]), (hips, TARGETS["hips"])):
        if value:
            path = folder / f"{target}-{'incr' if value > 0 else 'decr'}.target.gz"
            targets.load_target(base, str(path), weight=abs(value))
    bpy.context.view_layer.update()
    shown = base.evaluated_get(bpy.context.evaluated_depsgraph_get())
    mesh = bpy.data.meshes.new_from_object(shown)
    mesh.transform(base.matrix_world)
    mesh.materials.clear()
    old = base.data
    bpy.data.objects.remove(base)
    bpy.data.meshes.remove(old)
    points = np.array([v.co for v in mesh.vertices])
    mesh.transform(_down(points))
    mesh.name = name
    mesh.shade_smooth()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def _down(points):
    from mathutils import Matrix

    middle = points[np.abs(points[:, 2] - 0.62 * points[:, 2].max()) < 0.02]
    middle = middle[np.abs(middle[:, 0]) < 0.2]
    return Matrix.Translation(
        (0, -float(middle[:, 1].min() + middle[:, 1].max()) / 2, -float(points[:, 2].min()))
    )

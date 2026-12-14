# SPDX-License-Identifier: GPL-3.0-only
from .blender import operators, prefs
from .delivery import ops as _delivery_ops  # noqa: F401  registers operations
from .geometry import ops as _geometry_ops  # noqa: F401  registers operations
from .project import ops as _project_ops  # noqa: F401  registers operations
from .scene import ops as _scene_ops
from .ui import panels


def register():
    prefs.register()
    _scene_ops.register()
    operators.register()
    panels.register()


def unregister():
    panels.unregister()
    operators.unregister()
    _scene_ops.unregister()
    prefs.unregister()

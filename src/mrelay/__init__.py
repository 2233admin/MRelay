# SPDX-License-Identifier: GPL-3.0-only
from . import ui
from .blender import operators, prefs
from .delivery import ops as _delivery_ops  # noqa: F401  registers operations
from .generation import ops as _generation_ops  # noqa: F401  registers operations
from .geometry import ops as _geometry_ops  # noqa: F401  registers operations
from .interaction import ops as interaction_ops
from .lookdev import ops as _lookdev_ops  # noqa: F401  registers operations
from .project import ops as _project_ops  # noqa: F401  registers operations
from .scene import ops as _scene_ops
from .scene import space_map as _space_map
from .shots import ops as _shots_ops  # noqa: F401  registers operations


def register():
    prefs.register()
    _scene_ops.register()
    _space_map.register()
    interaction_ops.register()
    operators.register()
    ui.register()


def unregister():
    ui.unregister()
    operators.unregister()
    interaction_ops.unregister()
    _space_map.unregister()
    _scene_ops.unregister()
    prefs.unregister()

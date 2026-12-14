# SPDX-License-Identifier: GPL-3.0-only
from .blender import operators, prefs
from .interaction import ops as interaction_ops
from .lookdev import ops as _lookdev_ops  # noqa: F401  registers operations
from .project import ops as _project_ops  # noqa: F401  registers operations
from .shots import ops as _shots_ops  # noqa: F401  registers operations
from .ui import panels


def register():
    prefs.register()
    interaction_ops.register()
    operators.register()
    panels.register()


def unregister():
    panels.unregister()
    operators.unregister()
    interaction_ops.unregister()
    prefs.unregister()

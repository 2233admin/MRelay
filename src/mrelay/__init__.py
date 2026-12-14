# SPDX-License-Identifier: GPL-3.0-only
from .blender import operators, prefs
from .delivery import ops as _delivery_ops  # noqa: F401  registers operations
from .project import ops as _project_ops  # noqa: F401  registers operations
from .ui import panels


def register():
    prefs.register()
    operators.register()
    panels.register()


def unregister():
    panels.unregister()
    operators.unregister()
    prefs.unregister()

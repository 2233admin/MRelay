# SPDX-License-Identifier: GPL-3.0-only
from .blender import operators, prefs
from .generation import ops as _generation_ops  # noqa: F401  registers operations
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

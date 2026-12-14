# SPDX-License-Identifier: GPL-3.0-only
from .agent import logic as _agent_logic
from .agent import ops as _agent_ops  # noqa: F401  registers plan operations
from .agent import runtime as _runtime
from .blender import operators, prefs
from .core.ops import REGISTRY
from .delivery import ops as _delivery_ops  # noqa: F401  registers operations
from .generation import ops as _generation_ops  # noqa: F401  registers operations
from .geometry import ops as _geometry_ops  # noqa: F401  registers operations
from .interaction import ops as interaction_ops
from .lookdev import ops as _lookdev_ops  # noqa: F401  registers operations
from .project import ops as _project_ops  # noqa: F401  registers operations
from .scene import ops as _scene_ops
from .scheduling import runner as _scheduler
from .shots import ops as _shots_ops  # noqa: F401  registers operations
from .ui import panels


def register():
    prefs.register()
    _runtime.set_runtime(prefs.runtime())
    _scene_ops.register()
    _scheduler.register()
    interaction_ops.register()
    operators.register()
    panels.register()
    _agent_logic.export_tool_schemas(REGISTRY, prefs.project_root() / ".mrelay" / "tool_schemas.json")


def unregister():
    _scheduler.unregister()
    _runtime.set_runtime(None)
    panels.unregister()
    operators.unregister()
    interaction_ops.unregister()
    _scene_ops.unregister()
    prefs.unregister()

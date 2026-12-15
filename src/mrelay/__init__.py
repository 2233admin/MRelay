# SPDX-License-Identifier: GPL-3.0-only
from . import ui
from .agent import effects, mcp_ops
from .agent import logic as _agent_logic
from .agent import ops as _agent_ops  # noqa: F401  registers operations
from .agent import runtime as _runtime
from .agent.background import ops as _background_ops  # noqa: F401  registers operations
from .agent.build import ops as _build_ops  # noqa: F401  registers operations
from .agent.nodes import ops as _nodes_ops  # noqa: F401  registers operations
from .agent.observe import ops as _observe_ops  # noqa: F401  registers operations
from .agent.review import ops as _review_ops  # noqa: F401  registers operations
from .agent.scene_context import ops as _scene_context_ops  # noqa: F401  registers operations
from .agent.skills import ops as _skills_ops  # noqa: F401  registers operations
from .agent.squad import ops as _squad_ops  # noqa: F401  registers operations
from .agent.themes import ops as _theme_ops  # noqa: F401  registers operations
from .agent.tidy import ops as _tidy_ops  # noqa: F401  registers operations
from .automation import ops as _automation_ops  # noqa: F401  registers operations
from .blender import operators, prefs
from .conversation import ops as _conversation_ops  # noqa: F401  registers operations
from .core.ops import REGISTRY
from .delivery import ops as _delivery_ops  # noqa: F401  registers operations
from .generation import ops as _generation_ops  # noqa: F401  registers operations
from .geometry import ops as _geometry_ops  # noqa: F401  registers operations
from .interaction import ops as interaction_ops
from .lighting import ops as _lighting_ops  # noqa: F401  registers operations
from .lookdev import ops as _lookdev_ops  # noqa: F401  registers operations
from .project import ops as _project_ops  # noqa: F401  registers operations
from .scene import ops as _scene_ops
from .scene import space_map as _space_map
from .scheduling import ops as _scheduling_ops  # noqa: F401  registers operations
from .scheduling import runner as _scheduler
from .shots import ops as _shots_ops  # noqa: F401  registers operations


def register():
    prefs.register()
    effects.apply(REGISTRY)
    _runtime.set_runtime(prefs.runtime())
    _scene_ops.register()
    _space_map.register()
    _scheduler.register()
    interaction_ops.register()
    operators.register()
    ui.register()
    _agent_logic.export_tool_schemas(REGISTRY, prefs.project_root() / ".mrelay" / "tool_schemas.json")


def unregister():
    mcp_ops.shutdown()
    ui.unregister()
    operators.unregister()
    interaction_ops.unregister()
    _scheduler.unregister()
    _space_map.unregister()
    _scene_ops.unregister()
    _runtime.set_runtime(None)
    prefs.unregister()

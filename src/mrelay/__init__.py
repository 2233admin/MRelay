# SPDX-License-Identifier: GPL-3.0-only
from . import ui
from .agent import acp_ops as _acp_ops  # noqa: F401  registers operations
from .agent import effects, mcp_ops, rust_host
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
from .asset import around_ops as _asset_around  # noqa: F401  registers operations
from .asset import eyes_ops as _asset_eyes  # noqa: F401  registers operations
from .asset import film_ops as _asset_film  # noqa: F401  registers operations
from .asset import layers_ops as _asset_layers  # noqa: F401  registers operations
from .asset import live_ops as _asset_live
from .asset import moments_ops as _asset_moments  # noqa: F401  registers operations
from .asset import ops as _asset_ops  # noqa: F401  registers operations
from .asset import place_ops as _asset_place  # noqa: F401  registers operations
from .asset import recorder as _asset_recorder
from .asset import rim_ops as _asset_rim  # noqa: F401  registers operations
from .asset import sections_ops as _asset_sections  # noqa: F401  registers operations
from .asset import story_ops as _asset_story  # noqa: F401  registers operations
from .asset import views_ops as _asset_views  # noqa: F401  registers operations
from .asset import walk as _asset_walk  # noqa: F401  registers operations
from .asset import whole_ops as _asset_whole  # noqa: F401  registers operations
from .asset import wires_ops as _asset_wires  # noqa: F401  registers operations
from .automation import ops as _automation_ops  # noqa: F401  registers operations
from .blender import operators, prefs
from .builtin import ops as _builtin_ops  # noqa: F401  registers operations
from .character import body_ops as _body_ops  # noqa: F401  registers operations
from .character import deliver as _deliver_ops  # noqa: F401  registers operations
from .character import dna_ops as _dna_ops  # noqa: F401  registers operations
from .character import figure_ops as _figure_ops  # noqa: F401  registers operations
from .character import foot as _foot_ops  # noqa: F401  registers operations
from .character import ops as _character_ops  # noqa: F401  registers operations
from .character import trim_ops as _trim_ops  # noqa: F401  registers operations
from .character import wear_ops as _wear_ops  # noqa: F401  registers operations
from .character.groom import lines as _groom_lines  # noqa: F401  registers operations
from .character.groom import ops as _groom_ops  # noqa: F401  registers operations
from .character.groom import props as _groom_props
from .character.groom import strands_ops as _strands_ops  # noqa: F401  registers operations
from .conversation import ops as _conversation_ops  # noqa: F401  registers operations
from .core import requests_gate
from .core.ops import REGISTRY
from .delivery import ops as _delivery_ops  # noqa: F401  registers operations
from .generation import ops as _generation_ops  # noqa: F401  registers operations
from .geometry import interactive as _geometry_tools
from .geometry import ops as _geometry_ops  # noqa: F401  registers operations
from .geometry import wiring_ops as _wiring_ops  # noqa: F401  registers operations
from .interaction import ops as interaction_ops
from .lighting import ops as _lighting_ops  # noqa: F401  registers operations
from .lookdev import cel_ops as _cel_ops  # noqa: F401  registers operations
from .lookdev import cel_surface as _cel_surface  # noqa: F401  registers operations
from .lookdev import eye_cry as _eye_cry  # noqa: F401  registers operations
from .lookdev import eye_ops as _eye_ops  # noqa: F401  registers operations
from .lookdev import eye_tears as _eye_tears  # noqa: F401  registers operations
from .lookdev import film_ops as _film_ops  # noqa: F401  registers operations
from .lookdev import front as _front  # noqa: F401  registers operations
from .lookdev import hologram as _hologram  # noqa: F401  registers operations
from .lookdev import knit as _knit  # noqa: F401  registers operations
from .lookdev import light_through as _light_through  # noqa: F401  registers operations
from .lookdev import material_post as _material_post  # noqa: F401  registers operations
from .lookdev import ops as _lookdev_ops  # noqa: F401  registers operations
from .lookdev import painted_ops as _painted_ops  # noqa: F401  registers operations
from .lookdev import peel as _peel  # noqa: F401  registers operations
from .lookdev import pencil_ops as _pencil_ops  # noqa: F401  registers operations
from .lookdev import photo_ops as _photo_ops  # noqa: F401  registers operations
from .lookdev import picture_ops as _picture_ops  # noqa: F401  registers operations
from .lookdev import prints as _prints  # noqa: F401  registers operations
from .lookdev import real_size as _real_size  # noqa: F401  registers operations
from .lookdev import shade_table as _shade_table  # noqa: F401  registers operations
from .lookdev import shader_ops as _shader_ops  # noqa: F401  registers operations
from .lookdev import sheer as _sheer  # noqa: F401  registers operations
from .lookdev import shelf as _shelf
from .lookdev import shelf_ops as _shelf_ops  # noqa: F401  registers operations
from .lookdev import showcase as _showcase  # noqa: F401  registers operations
from .lookdev import skin as _skin  # noqa: F401  registers operations
from .lookdev import slab as _slab  # noqa: F401  registers operations
from .lookdev import snow as _snow  # noqa: F401  registers operations
from .lookdev import snow_field as _snow_field  # noqa: F401  registers operations
from .lookdev import squirt as _squirt  # noqa: F401  registers operations
from .lookdev import stocking as _stocking  # noqa: F401  registers operations
from .lookdev import strands as _strands  # noqa: F401  registers operations
from .lookdev import thick as _thick  # noqa: F401  registers operations
from .lookdev import thin_film as _thin_film  # noqa: F401  registers operations
from .lookdev import tool_ops as _tool_ops  # noqa: F401  registers operations
from .lookdev import toon_ops as _toon_ops  # noqa: F401  registers operations
from .lookdev import wet as _wet  # noqa: F401  registers operations
from .lookdev import zone_ops as _zone_ops  # noqa: F401  registers operations
from .loop import ops as _loop_ops  # noqa: F401  registers operations
from .memory import ops as _memory_ops  # noqa: F401  registers operations
from .modeling import ops as _modeling_ops  # noqa: F401  registers operations
from .notify import ops as _notify_ops  # noqa: F401  registers operations
from .project import drop as _drop
from .project import library_ops as _library_ops
from .project import ops as _project_ops  # noqa: F401  registers operations
from .recipe import ops as _recipe_ops  # noqa: F401  registers operations
from .scene import match_ops as _match_ops  # noqa: F401  registers operations
from .scene import ops as _scene_ops
from .scene import space_map as _space_map
from .scheduling import ops as _scheduling_ops  # noqa: F401  registers operations
from .scheduling import runner as _scheduler
from .shots import ops as _shots_ops  # noqa: F401  registers operations
from .tailor import ops as _tailor_ops  # noqa: F401  registers operations
from .vision import kit as _kit_ops  # noqa: F401  registers operations
from .vision import ops as _vision_ops  # noqa: F401  registers operations

_infheart = None


def _register_original() -> bool:
    """Register the ported original; it brings the combined preferences. False if it cannot load here."""
    global _infheart
    try:
        from . import infheart

        infheart.register()
    except Exception:
        import traceback

        traceback.print_exc()
        _infheart = None
        return False
    _infheart = infheart
    return True


def register():
    requests_gate.configure(prefs.egress_policy)
    prefs.register(own=not _register_original())
    effects.apply(REGISTRY)
    _runtime.set_runtime(prefs.runtime())
    _scene_ops.register()
    _space_map.register()
    _scheduler.register()
    interaction_ops.register()
    _geometry_tools.register()
    _groom_props.register()
    operators.register()
    _drop.register()
    _shelf.register()
    _library_ops.register_timers()
    ui.register()
    rust_host.register()
    _asset_recorder.register()
    _agent_logic.export_tool_schemas(REGISTRY, prefs.project_root() / ".mrelay" / "tool_schemas.json")


def unregister():
    global _infheart
    _asset_live.unregister()
    _asset_recorder.unregister()
    mcp_ops.shutdown()
    rust_host.unregister()
    ui.unregister()
    _library_ops.unregister_timers()
    _shelf.unregister()
    _drop.unregister()
    operators.unregister()
    _groom_props.unregister()
    _geometry_tools.unregister()
    interaction_ops.unregister()
    _scheduler.unregister()
    _space_map.unregister()
    _scene_ops.unregister()
    _runtime.set_runtime(None)
    prefs.unregister()
    if _infheart is not None:
        _infheart.unregister()
        _infheart = None
    requests_gate.configure(None)

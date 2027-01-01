"""Native sidebar UI: Panel, sub-panels, UIList, popover. No gpu/blf drawing here.

bpy is imported lazily so `ui.catalog` and `ui.logic` stay importable in plain Python tests.
"""

from __future__ import annotations

import contextlib


def panels() -> tuple[type, ...]:
    from . import agent, groom, history, library, production, project, services, viewport

    return (
        *project.classes,
        *library.PANELS,
        *production.classes[:2],
        *history.PANELS,
        *groom.PANELS,  # below 建模
        *production.classes[2:],
        *viewport.classes,
        *agent.classes,
        *services.classes,
    )


def _reload_logs(*_args):
    import bpy

    from . import common

    wm = bpy.context.window_manager
    if wm is not None and hasattr(wm, "mrelay_ui"):
        with contextlib.suppress(KeyError, OSError):
            common.load_logs(wm.mrelay_ui)


def _first_load():
    _reload_logs()


def register():
    import bpy

    from . import common, groom, history, library, menu, viewport

    common.register()
    for cls in panels():
        bpy.utils.register_class(cls)
    library.register()
    groom.register()
    history.register()
    menu.register()
    viewport.register()
    bpy.app.handlers.load_post.append(bpy.app.handlers.persistent(_reload_logs))
    bpy.app.timers.register(_first_load, first_interval=0.1)


def unregister():
    import bpy

    from . import common, groom, history, library, menu, viewport

    if bpy.app.timers.is_registered(_first_load):
        bpy.app.timers.unregister(_first_load)
    if _reload_logs in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.remove(_reload_logs)
    viewport.unregister()
    menu.unregister()
    history.unregister()
    groom.unregister()
    library.unregister()
    for cls in reversed(panels()):
        bpy.utils.unregister_class(cls)
    common.unregister()

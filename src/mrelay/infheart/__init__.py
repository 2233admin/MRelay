# Ported from InfHeartOS __init__.py
bl_info = {
    "name": "InfHeartOS",
    "author": "Tripo",
    "version": (1, 0, 18),
    "blender": (5, 0, 0),
    "location": "3DView->Panel",
    "category": "AI",
}

import sys  # noqa: E402

import bpy  # noqa: E402

from .runtime_support import check_runtime  # noqa: E402

# Fail before importing business modules or native dependencies.
check_runtime(bpy.app.version)

modules = [
    "src",
]

from pathlib import Path
from . import imgui_compat  # noqa: F401  official slimgui + the few calls the original fork added

from .src.customization_bootstrap import capture_existing_installation
from .src.logger import _default_logfile

# Imports below may create default Agent files. Freeze prior-install evidence
# before importing Studio or utilities that can initialize local services.
capture_existing_installation(log_directory=_default_logfile().parent, user_home=Path.home())


reg, unreg = bpy.utils.register_submodule_factory(__package__, modules)

from .src.utils import debug_time  # noqa: E402


@debug_time
def register():
    from .src.addon_identity import prepare_legacy_upgrade, finish_legacy_upgrade

    prepare_legacy_upgrade(__package__)
    reg()
    finish_legacy_upgrade()
    _native_backend().register()


def _native_backend():
    """MRelay's production backend. Its sidebar panels fold under one parent in this host."""
    from . import native
    from .native.mcp import ui  # noqa: F401  otherwise loaded only when it registers

    for name, module in list(sys.modules.items()):
        if not name.startswith(native.__name__):
            continue
        for cls in vars(module).values():
            if (isinstance(cls, type) and issubclass(cls, bpy.types.Panel) and cls.__module__ == name
                    and getattr(cls, "bl_category", "") == "MRelay" and not getattr(cls, "bl_parent_id", "")):
                cls.bl_parent_id = "MRELAY_PT_studio"
                cls.bl_options = set(getattr(cls, "bl_options", ())) | {"DEFAULT_CLOSED"}
    return native


def _purge_src_modules() -> None:
    """
    清掉整棵 src 模块树: register_submodule_factory 只删直接子模块, 深层模块残留会导致 reg/unreg 后新旧状态混杂
    """
    root = f"{__package__}.src"
    prefix = f"{root}."
    for name in [n for n in sys.modules if n == root or n.startswith(prefix)]:
        sys.modules.pop(name, None)


def unregister():
    # Imported here: the src tree is purged below and rebuilt on the next enable.
    from .src.utils.blender_dialogs import keep_open_dialog_classes

    from . import native

    native.unregister()
    try:
        with keep_open_dialog_classes():
            unreg()
    finally:
        _purge_src_modules()

# Copyright 2021 MMD Tools authors
# This file is part of MMD Tools.

import inspect
import typing
from pathlib import Path

import bpy

__all__ = (
    "init",
    "register",
    "unregister",
)

blender_version = bpy.app.version

modules = None
ordered_classes = None


def init(package_name):
    global modules, ordered_classes

    modules = get_all_submodules(Path(__file__).parent, package_name)
    ordered_classes = get_ordered_classes_to_register(modules)


def register():
    for cls in ordered_classes:
        bpy.utils.register_class(cls)

    for module in modules:
        if module.__name__ == __name__:
            continue
        if hasattr(module, "register"):
            module.register()


def unregister():
    for cls in reversed(ordered_classes):
        bpy.utils.unregister_class(cls)

    for module in modules:
        if module.__name__ == __name__:
            continue
        if hasattr(module, "unregister"):
            module.unregister()


# Import modules
#################################################


def get_all_submodules(directory, package_name):
    from . import auto_scene_setup as mod0
    from . import bpyutils as mod1
    from .compat import action_compat as mod2
    from .compat import versions as mod3
    from .core import bone as mod4
    from .core import camera as mod5
    from .core import exceptions as mod6
    from .core import light as mod7
    from .core import material as mod8
    from .core import model as mod9
    from .core import morph as mod10
    from .core.pmd import importer as mod11
    from .core.pmx import exporter as mod12
    from .core.pmx import importer as mod13
    from .core import rigid_body as mod14
    from .core import sdef as mod15
    from .core import shader as mod16
    from .core import translations as mod17
    from .core.vmd import exporter as mod18
    from .core.vmd import importer as mod19
    from .core.vpd import exporter as mod20
    from .core.vpd import importer as mod21
    from . import cycles_converter as mod22
    from . import handlers as mod23
    from .operators import animation as mod24
    from .operators import camera as mod25
    from .operators import display_item as mod26
    from .operators import fileio as mod27
    from .operators import light as mod28
    from .operators import material as mod29
    from .operators import misc as mod30
    from .operators import model as mod31
    from .operators import model_edit as mod32
    from .operators import morph as mod33
    from .operators import rigid_body as mod34
    from .operators import sdef as mod35
    from .operators import translations as mod36
    from .operators import view as mod37
    from . import preferences as mod38
    from .properties import camera as mod39
    from .properties import material as mod40
    from .properties import morph as mod41
    from .properties import pose_bone as mod42
    from .properties import rigid_body as mod43
    from .properties import root as mod44
    from .properties import translations as mod45
    from . import translations as mod46
    from . import utils as mod47
    return [mod0, mod1, mod2, mod3, mod4, mod5, mod6, mod7, mod8, mod9, mod10, mod11, mod12, mod13, mod14, mod15, mod16, mod17, mod18, mod19, mod20, mod21, mod22, mod23, mod24, mod25, mod26, mod27, mod28, mod29, mod30, mod31, mod32, mod33, mod34, mod35, mod36, mod37, mod38, mod39, mod40, mod41, mod42, mod43, mod44, mod45, mod46, mod47]


# Find classes to register
#################################################


def get_ordered_classes_to_register(modules):
    return toposort(get_register_deps_dict(modules))


def get_register_deps_dict(modules):
    my_classes = set(iter_my_classes(modules))
    my_classes_by_idname = {cls.bl_idname: cls for cls in my_classes if hasattr(cls, "bl_idname")}

    deps_dict = {}
    for cls in my_classes:
        deps_dict[cls] = set(iter_my_register_deps(cls, my_classes, my_classes_by_idname))
    return deps_dict


def iter_my_register_deps(cls, my_classes, my_classes_by_idname):
    yield from iter_my_deps_from_annotations(cls, my_classes)
    yield from iter_my_deps_from_parent_id(cls, my_classes_by_idname)


def iter_my_deps_from_annotations(cls, my_classes):
    for value in typing.get_type_hints(cls, {}, {}).values():
        dependency = get_dependency_from_annotation(value)
        if dependency is not None:
            if dependency in my_classes:
                yield dependency


def get_dependency_from_annotation(value):
    if blender_version >= (2, 93):
        if isinstance(value, bpy.props._PropertyDeferred):
            return value.keywords.get("type")
    elif isinstance(value, tuple) and len(value) == 2:
        if value[0] in {bpy.props.PointerProperty, bpy.props.CollectionProperty}:
            return value[1]["type"]
    return None


def iter_my_deps_from_parent_id(cls, my_classes_by_idname):
    if bpy.types.Panel in cls.__bases__:
        parent_idname = getattr(cls, "bl_parent_id", None)
        if parent_idname is not None:
            parent_cls = my_classes_by_idname.get(parent_idname)
            if parent_cls is not None:
                yield parent_cls


def iter_my_classes(modules):
    base_types = get_register_base_types()
    for cls in get_classes_in_modules(modules):
        if any(base in base_types for base in cls.__bases__):
            if not getattr(cls, "is_registered", False):
                yield cls


def get_classes_in_modules(modules):
    classes = set()
    for module in modules:
        classes.update(iter_classes_in_module(module))
    return classes


def iter_classes_in_module(module):
    for value in module.__dict__.values():
        if inspect.isclass(value):
            yield value


def get_register_base_types():
    # fmt: off
    return {getattr(bpy.types, name) for name in [
        "Panel", "Operator", "PropertyGroup",
        "AddonPreferences", "Header", "Menu",
        "Node", "NodeSocket", "NodeTree",
        "UIList", "RenderEngine",
        "Gizmo", "GizmoGroup",
        "FileHandler",
    ]}
    # fmt: on


# Find order to register to solve dependencies
#################################################


def toposort(deps_dict):
    # Test for circular dependencies
    if deps_dict:
        test_deps = {k: v.copy() for k, v in deps_dict.items()}
        for _ in range(len(deps_dict)):
            resolved = [k for k, v in test_deps.items() if not v]
            if not resolved:
                raise ValueError(f"Circular dependency detected: {list(test_deps.keys())}")
            for k in resolved:
                del test_deps[k]
            for v in test_deps.values():
                v -= set(resolved)
            if not test_deps:
                break

    # Perform topological sort
    sorted_list = []
    sorted_values = set()
    while len(deps_dict) > 0:
        unsorted = []
        for value, deps in deps_dict.items():
            if len(deps) == 0:
                sorted_list.append(value)
                sorted_values.add(value)
            else:
                unsorted.append(value)
        deps_dict = {value: deps_dict[value] - sorted_values for value in unsorted}
    return sorted_list

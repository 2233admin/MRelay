# SPDX-License-Identifier: GPL-3.0-only
# Adapted from Tripo InfHeartOS on 2026-12-14 for the MRelay add-on.
# src/studio/seamless/material.py. Local filenames and private image datablocks.
from __future__ import annotations
import bpy
from pathlib import Path

# Custom property on the material naming the colour map it was built from, so reapplying reuses it.
_SOURCE_PROP = "mrelay_texture_key"
_BUMP_STRENGTH = 0.25
_BOX_BLEND = 0.25
_COLUMN = 300.0
# Maps a material wears, beside the colour map.
MAP_ROLES = ("base_color", "normal", "height", "roughness", "occlusion")


def _socket(sockets: bpy.types.NodeInputs | bpy.types.NodeOutputs, identifier: str) -> bpy.types.NodeSocket:
    """A socket by its stable identifier; display names change between Blender versions."""
    return next(socket for socket in sockets if socket.identifier == identifier)


def _image_node(tree: bpy.types.NodeTree, path: str, *, color: bool, box: bool,
                location: tuple[float, float]) -> bpy.types.ShaderNodeTexImage:
    node = tree.nodes.new("ShaderNodeTexImage")
    image = bpy.data.images.load(path, check_existing=False)
    image.colorspace_settings.is_data = not color
    if not color:
        image.colorspace_settings.name = "Non-Color"
    node.image = image
    node.extension = "REPEAT"
    if box:
        node.projection = "BOX"
        node.projection_blend = _BOX_BLEND
    node.location = location
    return node


def _existing(base_color: str) -> bpy.types.Material | None:
    for material in bpy.data.materials:
        if material.library is None and material.get(_SOURCE_PROP) == base_color and material.node_tree is not None:
            return material
    return None


def _require_maps(base_color: str) -> dict[str, str]:
    folder = Path(base_color).parent
    maps = {role: str(folder / name) for role, name in zip(MAP_ROLES, (
        "BaseColor.png", "NormalGL.png", "Height.png", "Roughness.png", "AO.png"))}
    if any(not Path(maps[role]).is_file() for role in MAP_ROLES):
        raise FileNotFoundError("上次输出缺少贴图，请先导出 PBR 五张图")
    return maps


def build_material(base_color: str, name: str, *, use_uv: bool, shared: bool = True) -> bpy.types.Material:
    """A node material wearing every map; UV mapped, or box projected for meshes without UVs.

    ``shared`` materials are reused by every later apply of the same texture;
    a private one (a preview's own copy, freed with the preview) never is.
    """
    maps = _require_maps(base_color)
    suffix = "UV" if use_uv else "Box"
    key = f"{base_color}|{suffix}"
    material = _existing(key) if shared else None
    if material is not None:
        return material
    material = bpy.data.materials.new(f"{name} ({suffix})")
    if shared:
        material[_SOURCE_PROP] = key
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    output.location = (_COLUMN * 2, 0)
    shader = tree.nodes.new("ShaderNodeBsdfPrincipled")
    shader.location = (_COLUMN, 0)
    tree.links.new(_socket(shader.outputs, "BSDF"), _socket(output.inputs, "Surface"))

    coords = tree.nodes.new("ShaderNodeTexCoord")
    coords.location = (-_COLUMN * 4, 0)
    mapping = tree.nodes.new("ShaderNodeMapping")
    mapping.location = (-_COLUMN * 3, 0)
    tree.links.new(_socket(coords.outputs, "UV" if use_uv else "Generated"), _socket(mapping.inputs, "Vector"))
    vector = _socket(mapping.outputs, "Vector")

    box = not use_uv
    base = _image_node(tree, maps["base_color"], color=True, box=box, location=(-_COLUMN * 2, 300))
    occlusion = _image_node(tree, maps["occlusion"], color=False, box=box, location=(-_COLUMN * 2, 20))
    roughness = _image_node(tree, maps["roughness"], color=False, box=box, location=(-_COLUMN * 2, -260))
    images = [base, occlusion, roughness]
    # The normal map is derived from the height map, so a mesh wears exactly one of them: a bump on top of the
    # normal map would count the same relief twice and turn fine grain into noise. A tangent-space normal map
    # needs UV tangents; box projection bumps the height instead.
    if use_uv:
        relief = _image_node(tree, maps["normal"], color=False, box=False, location=(-_COLUMN * 2, -540))
    else:
        relief = _image_node(tree, maps["height"], color=False, box=True, location=(-_COLUMN * 2, -540))
    images.append(relief)
    for node in images:
        tree.links.new(vector, _socket(node.inputs, "Vector"))

    multiply = tree.nodes.new("ShaderNodeMix")
    multiply.data_type = "RGBA"
    multiply.blend_type = "MULTIPLY"
    multiply.location = (-_COLUMN, 300)
    _socket(multiply.inputs, "Factor_Float").default_value = 1.0
    tree.links.new(_socket(base.outputs, "Color"), _socket(multiply.inputs, "A_Color"))
    tree.links.new(_socket(occlusion.outputs, "Color"), _socket(multiply.inputs, "B_Color"))
    tree.links.new(_socket(multiply.outputs, "Result_Color"), _socket(shader.inputs, "Base Color"))
    tree.links.new(_socket(roughness.outputs, "Color"), _socket(shader.inputs, "Roughness"))

    if use_uv:
        normal_map = tree.nodes.new("ShaderNodeNormalMap")
        normal_map.space = "TANGENT"
        normal_map.location = (-_COLUMN, -540)
        tree.links.new(_socket(relief.outputs, "Color"), _socket(normal_map.inputs, "Color"))
        tree.links.new(_socket(normal_map.outputs, "Normal"), _socket(shader.inputs, "Normal"))
    else:
        bump = tree.nodes.new("ShaderNodeBump")
        bump.location = (-_COLUMN, -540)
        _socket(bump.inputs, "Strength").default_value = _BUMP_STRENGTH
        tree.links.new(_socket(relief.outputs, "Color"), _socket(bump.inputs, "Height"))
        tree.links.new(_socket(bump.outputs, "Normal"), _socket(shader.inputs, "Normal"))
    # Solid shading shows the active image node.
    tree.nodes.active = base
    return material

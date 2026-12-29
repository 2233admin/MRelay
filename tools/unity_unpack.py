# SPDX-License-Identifier: GPL-3.0-only
"""Unpack a Koikatsu Sunshine scene mod (.zipmod or .unity3d) into a folder that tools/unity_build.py opens.

python tools/unity_unpack.py MOD.zipmod OUT_FOLDER

Needs UnityPy, numpy and Pillow, not Blender and not the game. OUT_FOLDER gets scene.json (objects, materials,
lights), meshes/*.npz, textures/*.png and pack.json, a material pack for lookdev.toon_pack.

Reading Unity files is UnityPy's work (K0lb3, MIT). The axes follow kkbp-maps (kkbp-dev, MIT). What the
channels of an EndField/SceneLit picture mean and how its light table is laid out was read from the scene
packs of TalosShader (nekochan1122); the code here is our own. What a mod holds belongs to its makers: keep
it out of the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import re
import zipfile
from pathlib import Path

import numpy as np

FORMAT = ("mrelay-unity-scene", 1)
# Unity is left-handed with Y up, Blender right-handed with Z up: x to the left, z towards the viewer.
AXES = np.array(((-1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)))
WATTS = 4 * math.pi**2  # a Unity point light of 1 lights a white wall 1 m away to 1; Blender counts watts


# A toon material shows its shade with no lamp at all: here the baked light is the shade. Rim and creases
# are sized for a figure and wash over floors; floors and metal mirror in full. Fill makes up for the share
# that lamps leave to a key light, which is not there.
BAKED = {"Shade Tint": "#000000", "Rim": 0.0, "Contact": 0.0, "Fill": 1.6667, "Reflection": 1.0}
# Metal as the game has it: one sharp lobe, and the scene itself to mirror instead of a painted studio.
BAKED |= {"Metal Real": 1.0, "Metal Wide": 0.0, "Metal Studio": 0.0}


# ---- geometry


def points(values):
    """Unity positions or directions in Blender's axes."""
    return np.asarray(values, np.float64).reshape(-1, 3) @ AXES.T


def triangles(indices):
    """The mirror turns faces inside out, so their corners go round the other way."""
    return np.asarray(indices, np.int32).reshape(-1, 3)[:, ::-1]


def local_matrix(position, rotation, scale):
    x, y, z, w = rotation
    turn = np.array(
        (
            (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)),
            (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)),
            (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)),
        )
    )
    out = np.eye(4)
    out[:3, :3] = turn * np.asarray(scale, float)
    out[:3, 3] = position
    return out


def to_blender(matrix):
    """The same placement written in Blender's axes."""
    big = np.eye(4)
    big[:3, :3] = AXES
    return big @ matrix @ big.T


# ---- materials


def _clean(name):
    return re.sub(r"[^0-9A-Za-z_.-]+", "_", name).strip("_.") or "x"


def recipe(shader, floats, colors, textures):
    """How a material is painted: which channel of which picture is what.

    textures: slot -> (key, (scale x, y), (offset x, y)). A map is (slot, channels, low, high): read there,
    then spread from low to high. Works for EndField/SceneLit, Unity's Standard and Koikatsu's own names.
    """
    f, slot = floats.get, lambda *names: next((n for n in names if n in textures), None)

    def tint(*names):
        return next((list(colors[n]) for n in names if n in colors), [1.0, 1.0, 1.0, 1.0])

    out = {"kind": "surface", "uv": {}, "two_sided": f("_CullMode", f("_Cull", 2.0)) == 0}
    if "Sky" in shader:
        return out | {"kind": "sky"}
    if "VFX" in shader or "Particles" in shader:
        return out | {"kind": "effect", "effect": effect(floats, colors, textures)}
    if "_BaseTextureMapCount" in floats:
        count = f("_BaseTextureMapCount")
        base, nrm, mro = slot("_BaseColorMap"), slot("_NrmMap"), slot("_MROMap")
        low, high = f("_RoughnessMin", 0.0), f("_RoughnessMax", 1.0)
        flat = f("_Metallic", 0.0)
        shade = 1.0 - f("_OcclusionStrength", 0.0)
        if count > 0.5:  # normal, roughness and occlusion share one picture
            metal = (base, "a", 0.0, 1.0) if base and count < 1.5 else flat
            rough = (nrm, "b", low, high) if nrm else high
            occlusion = (nrm, "a", shade, 1.0) if nrm else 1.0
        else:
            metal = (mro, "r", 0.0, 1.0) if mro else flat
            rough = (mro, "g", low, high) if mro else high
            occlusion = (mro, "b", shade, 1.0) if mro else 1.0
        masks = (
            ((base, "a"), (nrm, "b"), (nrm, "a")) if count > 0.5 else ((base, "a"), (base, "a"), (nrm, "a"))
        )
        glow = None
        if f("_EnableEmissiveMap", 0.0) > 0.5:
            picked = int(f("_EmissiveMaskChannel", 0.0))
            power = f("_EmissionScale", 1.0)
            if picked == 0 and slot("_EmissiveMap"):
                rest = [[c * f("_EmissiveType", 0.0) for c in tint(f"_EmissiveColor{k}")[:3]] for k in "GBA"]
                glow = {
                    "map": slot("_EmissiveMap"),
                    "colors": [tint("_EmissiveColor")[:3], *rest],
                    "gain": power,
                }
            elif picked and masks[min(picked, 3) - 1][0]:
                glow = {"mask": masks[min(picked, 3) - 1], "color": tint("_EmissiveColor")[:3], "gain": power}
            # The name says the opposite: 0 multiplies the glow by the paint.
            if glow:
                glow["painted"] = f("_AlbedoAffectEmissive", 1.0) < 0.5
        gain = f("_BaseColorBrighterScale", 1.0)
        out |= {
            "base": (base, "rgb") if base else None,
            "tint": [c * gain for c in tint("_BaseColor")[:3]] + [tint("_BaseColor")[3]],
            "cover": (f("_BaseColorTintCover", 0.0), tint("_BaseColor")[:3]),
            "normal": (nrm, "rg", f("_NormalScale", 1.0)) if nrm else None,
            "metal": metal,
            "roughness": rough,
            "occlusion": occlusion,
            "emission": glow,
        }
        if "Transparent" in shader:
            out |= {"kind": "glass", "opacity": (base, "a", 0.0, out["tint"][3]) if base else out["tint"][3]}
        elif f("_EnableAlphaTest", 0.0) > 0.5:
            channel = (base, "a") if f("_AlphaMaskChannel", 0.0) < 0.5 else (nrm, "a")
            out |= {"alpha": channel, "cutoff": f("_AlphaClipThreshold", 0.5)}
        if f("_BaseUVSet", 0.0) or f("_BasePbrMapUVSet", 0.0):
            out["uv"] = {base: int(f("_BaseUVSet", 0.0)), nrm: int(f("_BasePbrMapUVSet", 0.0))}
        return out
    base, nrm = slot("_MainTex", "_BaseMap", "_BaseColorMap"), slot("_BumpMap", "_NormalMap", "_NrmMap")
    gloss, glow = slot("_MetallicGlossMap"), slot("_EmissionMap")
    smooth = f("_GlossMapScale", 1.0) if gloss else f("_Glossiness", f("_Smoothness", 0.5))
    out |= {
        "base": (base, "rgb") if base else None,
        "tint": tint("_Color", "_BaseColor"),
        "normal": (nrm, "dxt", f("_BumpScale", f("_NormalMapScale", 1.0))) if nrm else None,
        "metal": (gloss, "r", 0.0, 1.0) if gloss else f("_Metallic", 0.0),
        "roughness": (gloss, "a", 1.0, 1.0 - smooth) if gloss else 1.0 - smooth,
        "occlusion": (slot("_OcclusionMap"), "g", 1.0 - f("_OcclusionStrength", 1.0), 1.0)
        if slot("_OcclusionMap")
        else 1.0,
        "emission": {"map": glow, "colors": [], "gain": 1.0, "tint": tint("_EmissionColor")[:3]}
        if glow
        else None,
    }
    mode = f("_Mode", 0.0)
    if mode == 1 and base:
        out |= {"alpha": (base, "a"), "cutoff": f("_Cutoff", 0.5)}
    elif mode > 1 or "alpha" in shader.lower() or "Transparent" in shader:
        out |= {"kind": "glass", "opacity": (base, "a", 0.0, out["tint"][3]) if base else out["tint"][3]}
    return out


def effect(floats, colors, textures):
    """The layers of a glowing sheet, as EndField/SceneVFX puts them together; see unity_build.py."""
    f, color = floats.get, lambda name, none: list(colors.get(name, none))
    layers = []
    for k, slot in enumerate(("_MainTex", "_SampleTex0", "_SampleTex1", "_SampleTex2")):
        name = slot.strip("_")
        if k and slot not in textures:
            continue
        _, scale, offset = textures.get(slot, (None, (1.0, 1.0), (0.0, 0.0)))
        use = lambda what, name=name: f(f"_{name}UseWeight{what}", 0.0)  # noqa: E731
        layers.append(
            {
                "slot": slot if slot in textures else None,
                "as_alpha": f(f"_Use{name}AsAlpha", 0.0),
                "from": color(f"_{name}UVWeights", (1, 0, 0, 0)),
                "turn": color(f"_{name}UVRotateMat", (1, 0, 0, 1)),
                "tile": (*scale, *offset),
                "clamp": f(f"_{name}Clamp", 0.0) > 0.5,
                "multiply": use(3) if k else 0.0,
                "weight": use(2) if k else 0.0,
                "add": use(4) if k else 0.0,
                "dissolve": use(5) if k else 0.0,
            }
        )
    gain = f("_TintColorIntensity", 1.0)
    tint = color("_TintColor", color("_Color", (1, 1, 1, 1)))
    on = lambda name: f(name, 0.0) > 0.5  # noqa: E731
    if f("_ColorMask", 15.0) == 0:
        blend = "none"  # drawn only to hide what is behind it
    elif f("_DstBlend", 1.0) == 0:
        blend = "solid"
    else:
        blend = "add" if on("_BlendMode") or f("_DstBlend", 1.0) == 1 else "over"
    return {
        "layers": layers,
        "tint": [c * gain for c in tint[:3]] + [tint[3] * f("_TintColorAlpha", 1.0)],
        "blend_tint": color("_BlendTint", (1, 1, 1, 1)),
        "blend_vertex": f("_BlendTintUseVertColor", 0.0),
        "vertex_color": not on("_DisableVertColor"),
        "second_uv": "uv0b" if f("_InParticle", 1.0) > 0.5 else "uv1",
        "masked": on("_UseMask"),
        "weighted": on("_UseWeightTex"),
        "dissolve": {
            "weight": f("_WeightTexIntensity", 0.0) * f("_DissolveUseWeight", 0.0),
            "start": f("_DissolveScheduleOffset", 0.0),
            "sharp": f("_DissolveEdgeSharp", 1.0),
            "edge": f("_DissolveEmissiveEdge", 0.0),
            "color": [c * gain for c in color("_DissolveEmissiveColor", (0, 0, 0, 0))[:3]],
            "per_corner": f("_InParticle", 0.0),
        }
        if on("_UseDissolve")
        else None,
        "fresnel": {
            "bias": f("_FresnelBias", 0.0),
            "power": f("_FresnelPower", 1.0),
            "flip": f("_FresnelFlip", 0.0),
            "alpha": f("_FresnelAffectOpacity", 0.0),
            "color": color("_FresnelColor", (1, 1, 1, 0)),
        }
        if on("_UseFresnel")
        else None,
        "near": [f(f"_NearCameraFadeDistance{k}", 0.0) for k in ("Start", "End", "Start2", "End2")]
        if on("_UseNearCameraFade")
        else None,
        "gain": f("_VFXIntensity", 1.0),
        "blend": blend,
        "pivot": points(color("_VfxPivot", (0, 0, 0, 0))[:3])[0].tolist(),
        "from_pivot": on("_LocalPivortSpace"),  # the game's own spelling
        "by_height": on("_UsePosYAsScreenV"),
        "by_depth": f("_ScreenUVUseDepth", 0.0),
        "unread": [n for n in ("_UseDisturb", "_UseDisturb2", "_UseHeightCut") if on(n)],
    }


def linear(values):
    values = np.asarray(values, np.float32)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def painted(values):
    values = np.clip(values, 0.0, 1.0)
    return np.where(values <= 0.0031308, values * 12.92, 1.055 * values ** (1 / 2.4) - 0.055)


def _channel(picture, name):
    return picture[..., "rgba".index(name)]


def cook(how, pictures):
    """The pictures of a recipe as plain ones: role -> array of 0 to 1, first row up. Numbers stay numbers.

    pictures: slot -> array (height, width, 4). Unity's packed pictures become what any program can read.
    """
    out = {}

    def level(entry):
        if not isinstance(entry, tuple):
            return float(entry)
        name, channel, low, high = entry
        return low + (high - low) * _channel(pictures[name], channel)

    if how.get("base"):
        rgb = linear(pictures[how["base"][0]][..., :3]) * np.asarray(how["tint"][:3], np.float32)
        amount, over = how.get("cover", (0.0, (0, 0, 0)))
        rgb = np.clip(rgb, 0, 1)
        rgb = rgb + (np.asarray(over, np.float32) - rgb) * amount
        out["base"] = painted(rgb)
    if how.get("normal"):
        name, packing, strength = how["normal"]
        source = pictures[name]
        # Unity may keep x in alpha and leave red white; else it is in red as usual.
        across = source[..., 3] if packing == "dxt" and source[..., 0].min() > 0.99 else source[..., 0]
        xy = np.stack((across, source[..., 1]), -1) * 2 - 1
        xy = np.where(np.abs(xy) < 0.012, 0, xy)
        z = np.sqrt(np.clip(1 - (xy**2).sum(-1, keepdims=True), 0, 1))
        n = np.concatenate((xy * strength, z), -1)
        n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
        out["normal"] = n * 0.5 + 0.5
    for role in ("metal", "roughness", "occlusion", "opacity"):
        if role in how:
            out[role] = level(how[role])
    if how.get("alpha"):
        name, channel = how["alpha"]
        out["alpha"] = _channel(pictures[name], channel)
    glow = how.get("emission")
    if glow:
        if "mask" in glow:
            shape = np.clip(_channel(pictures[glow["mask"][0]], glow["mask"][1]) / 0.9 - 0.0556, 0, 1)
            light = shape[..., None] * np.asarray(glow["color"], np.float32)
        elif glow["colors"]:
            source = pictures[glow["map"]]
            light = sum(
                source[..., k, None] * np.asarray(c, np.float32) for k, c in enumerate(glow["colors"])
            )
        else:
            light = linear(pictures[glow["map"]][..., :3]) * np.asarray(glow["tint"], np.float32)
        if glow.get("painted") and "base" in out and out["base"].shape[:2] == light.shape[:2]:
            light = light * linear(out["base"])
        peak = float(light.max()) * glow["gain"]
        if peak > 1e-4:  # a picture ends at white; how bright white is goes along as a number
            out["emission"], out["emission_strength"] = painted(light * glow["gain"] / peak), peak
    return out


def entry(name, files, how, tiles, baked=False):
    """One line of pack.json for lookdev.toon_pack. baked: the shade is light stored with the scene."""
    maps = {
        role: files[role]
        for role in ("base", "normal", "emission", "metal", "roughness", "occlusion", "alpha")
        if role in files
    }
    maps = {r: f if r in ("base", "normal", "emission") else f"{f}:r" for r, f in maps.items()}
    values = {"Lit Gain": 1.0}  # lamps have their true strength here, not a portrait's
    if baked:
        values |= BAKED
    for role, socket in (("metal", "Metal"), ("roughness", "Roughness")):
        if role not in maps and isinstance(how.get(role), (int, float)):
            values[socket] = round(float(how[role]), 4)
    line = {"match": name, "part": "cloth", "maps": maps, "values": values}
    tile = {r: list(tiles[r]) for r in maps if tiles.get(r, (1.0, 1.0)) != (1.0, 1.0)}
    return line | ({"tile": tile} if tile else {})


# ---- lights


def light_table(rows):
    """Lamps from an EndField scene light table: one row of 4-value cells per lamp.

    0 colour and "no cone"; 1 place and 1 / reach; 2 .z tube length or edge of the cone, .w its sharpness;
    3 .z switched off; 8 to 10 rows of the box the lamp stays in, seen from the lamp, -1 to 1; 11 direction.
    """
    lamps = []
    for row in np.asarray(rows, np.float64):
        color, color_w, place, shape, aim = row[0, :3], row[0, 3], row[1, :3], row[2], row[11, :3]
        if row[3, 2] > 0.5 or not color.max() > 0:
            continue
        strength = float(color.max())
        lamp = {
            "type": "point",
            "color": (color / strength).round(4).tolist(),
            "watts": round(strength * WATTS, 2),
            "place": points(place)[0].round(4).tolist(),
            "reach": round(1 / row[1, 3], 3) if row[1, 3] > 0 else 0.0,
            "aim": points(aim)[0].round(4).tolist(),
        }
        if row[11, 3] > 0.5:
            box = np.column_stack((row[8:11, :3] @ AXES.T, row[8:11, 3]))
            lamp["box"] = box.round(6).tolist()
        if int(color_w) & 1:
            if shape[2] > 0:
                lamp |= {"type": "tube", "length": round(float(shape[2]), 3)}
        else:
            inner = min(shape[2] + 1 / shape[3], 1.0) if shape[3] > 0 else 1.0
            lamp |= {
                "type": "spot",
                "angle": round(2 * math.acos(max(-1.0, min(1.0, shape[2]))), 4),
                "inner": round(2 * math.acos(max(-1.0, min(1.0, inner))), 4),
            }
        lamps.append(lamp)
    return lamps


# ---- the light that was baked, and the sky


def panorama(sky, clouds=None, hills=None, sun=(1, 1, 1), shade=(0.1, 0.1, 0.1), tint=(1, 1, 1, 1), spin=0.0,
             window=None, size=(1024, 2048)):  # fmt: skip
    """Sky, clouds and far hills as one picture for a Blender world, light as numbers, first row up.

    sky: the sky folded into a square (octahedron), first row v = 0; clouds: longitude and latitude, first up;
    hills: (lit by the sun, paint), first row up, filling the longitudes and latitudes of window.
    """
    rows, columns = size
    turn = (np.arange(columns) + 0.5) / columns * 2 * math.pi - math.pi
    rise = math.pi / 2 - (np.arange(rows) + 0.5) / rows * math.pi
    turn, rise = np.meshgrid(turn, rise)
    # The middle of a Blender world picture faces +X and it runs clockwise seen from above.
    look = np.stack((np.cos(rise) * np.cos(turn), -np.cos(rise) * np.sin(turn), np.sin(rise)), -1)
    x, y, z = np.moveaxis(look @ AXES, -1, 0)  # back to Unity

    def read(picture, u, v):
        h, w = picture.shape[:2]
        return picture[np.clip((v * h).astype(int), 0, h - 1), np.clip((u * w).astype(int), 0, w - 1)]

    length = np.abs(x) + np.abs(y) + np.abs(z)
    a, b = x / length, z / length
    out = read(sky, (a + b + 1) / 2, (a - b + 1) / 2)[..., :3] * np.clip(y * 10 + 1, 0, 1)[..., None]
    if clouds is not None:
        u = (np.arctan2(x, z) / (2 * math.pi) + 0.5 + spin) % 1.0
        v = np.arcsin(np.clip(y, -1, 1)) / math.pi + 0.5
        over = read(clouds, u, 1 - np.clip(v * 2 - 1, 0, 1))
        cover = np.clip(over[..., 3] * tint[3], 0, 1)[..., None] * (y >= 0)[..., None]
        out = out + (over[..., :3] * np.asarray(tint[:3]) - out) * cover
    if hills is not None:
        west, east, low, high = window
        u, v = (np.arctan2(z, x) - west) / (east - west), (np.arcsin(np.clip(y, -1, 1)) - low) / (high - low)
        inside = (u > 0) & (u < 1) & (v > 0) & (v < 1)
        lit, paint = (read(h, np.clip(u, 0, 1), 1 - np.clip(v, 0, 1)) for h in hills)
        cover = np.where(inside, lit[..., 3], 0.0)[..., None]
        far = (lit[..., :3] * np.asarray(sun) + paint[..., :3] * np.asarray(shade)) / np.maximum(cover, 0.002)
        out = out + (far - out) * np.clip(cover, 0, 1)
    return np.maximum(out, 0).astype(np.float32)


def dome(places, uv, picture, size=(512, 1024)):
    """The picture inside a sky ball as one for a Blender world, first row up. None for another shape.

    places: corners of the ball in Blender's axes, uv: where the picture (first row up) sits on them.
    """
    far = np.linalg.norm(places, axis=1)
    if far.min() < 50 or far.max() > far.min() * 1.05:
        return None
    look = places / far[:, None]
    turn, rise = np.arctan2(look[:, 1], look[:, 0]) / (2 * math.pi), np.arcsin(look[:, 2]) / math.pi
    side = np.abs(look[:, 2]) < 0.99  # at the poles every longitude meets
    if not side.any():
        return None
    for way in (1, -1):
        off = np.exp(2j * math.pi * (uv[side, 0] - way * turn[side]))
        if abs(off.mean()) > 0.999:
            break
    else:
        return None
    start = np.angle(off.mean()) / (2 * math.pi)
    slope, middle = np.polyfit(rise, uv[:, 1], 1)
    if np.abs(uv[:, 1] - slope * rise - middle).max() > 0.01:
        return None
    rows, columns = size
    lon = 0.5 - (np.arange(columns) + 0.5) / columns
    lat = 0.5 - (np.arange(rows) + 0.5) / rows
    h, w = picture.shape[:2]
    x = (start + way * lon) % 1.0 * w - 0.5
    y = np.clip((1 - (slope * lat + middle)) * h - 0.5, 0, h - 1)
    x0, y0 = np.floor(x).astype(int), np.minimum(np.floor(y).astype(int), h - 2)
    a, b = (x - x0)[None, :, None], (y - y0)[:, None, None]
    top, low = (picture[r][:, x0 % w] * (1 - a) + picture[r][:, (x0 + 1) % w] * a for r in (y0, y0 + 1))
    return (top * (1 - b) + low * b).astype(np.float32)


# ---- the bundle


class Bundle:
    """Objects of a Unity file by path id."""

    def __init__(self, data):
        import UnityPy

        self.env = UnityPy.load(data)
        self.objects = {o.path_id: o for o in self.env.objects}
        self.trees, self.pictures = {}, {}
        self.missing = set()

    def kind(self, name):
        return [i for i, o in self.objects.items() if o.type.name == name]

    def tree(self, pid):
        if pid not in self.trees:
            self.trees[pid] = self.objects[pid].read_typetree()
        return self.trees[pid]

    def at(self, pointer, wanted):
        """The object a pointer names, or None if it lies in another file: that is noted, never dropped."""
        if pointer["m_FileID"] == 0 and pointer["m_PathID"] in self.objects:
            return pointer["m_PathID"]
        if pointer["m_PathID"]:
            self.missing.add(f"{wanted}：{self._file(pointer['m_FileID'])}")
        return None

    def _file(self, number):
        outside = self.env.assets[0].externals
        return outside[number - 1].path if 0 < number <= len(outside) else "本文件里没有"

    def picture(self, pid, small=0):
        if pid not in self.pictures:
            image = self.objects[pid].read().image.convert("RGBA")
            if small and max(image.size) > small:
                image.thumbnail((small, small))
            while len(self.pictures) > 7:  # as numbers they are large: keep the last few
                del self.pictures[next(iter(self.pictures))]
            self.pictures[pid] = np.asarray(image, np.float32) / 255
        return self.pictures[pid]

    def floats(self, pid):
        """A picture of plain 16 or 32-bit numbers, first row v = 0."""
        texture = self.objects[pid].read()
        cells = np.frombuffer(texture.get_image_data(), "<f2" if texture.m_TextureFormat == 17 else "<f4")
        return cells.reshape(texture.m_Height, texture.m_Width, 4)


def bundles(path):
    """(name, bytes) of every Unity file in a mod, and what its manifest says."""
    data = path.read_bytes()
    if not zipfile.is_zipfile(io.BytesIO(data)):
        return [(path.name, data)], {}
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        names = archive.namelist()
        text = archive.read("manifest.xml").decode("utf-8-sig", "replace") if "manifest.xml" in names else ""
        found = [(n, archive.read(n)) for n in names if n.lower().endswith(".unity3d")]
    about = {}
    for key in ("guid", "name", "version", "author", "website", "description"):
        hit = re.search(rf"<{key}>(.*?)</{key}>", text, re.S)
        if hit:
            about[key] = hit[1].strip()
    if not found:
        raise SystemExit(f"{path.name} 里没有 .unity3d")
    return found, about


def _mesh(unity, pid, out):
    from UnityPy.helpers.MeshHelper import MeshHandler

    mesh = unity.objects[pid].read()
    handler = MeshHandler(mesh)
    handler.process()
    faces = handler.get_triangles()
    arrays = {
        "co": points(handler.m_Vertices).astype(np.float32),
        "tri": np.concatenate([triangles(part) for part in faces]) if faces else np.zeros((0, 3), np.int32),
        "slot": np.concatenate([np.full(len(np.ravel(p)) // 3, k, np.int32) for k, p in enumerate(faces)]),
    }
    if handler.m_Normals:
        arrays["normal"] = points(np.asarray(handler.m_Normals)[:, :3]).astype(np.float32)
    for k in range(4):
        uv = getattr(handler, f"m_UV{k}")
        if uv is not None and len(uv):
            uv = np.asarray(uv, np.float32)
            arrays[f"uv{k}"] = uv[:, :2]
            if uv.shape[1] == 4:  # Blender's layers hold two numbers
                arrays[f"uv{k}b"] = uv[:, 2:]
    if handler.m_Colors:
        arrays["color"] = np.asarray(handler.m_Colors, np.float32)
    file = f"meshes/{len(list((out / 'meshes').iterdir())):04d}.npz"
    np.savez(out / file, **arrays)
    skin = getattr(mesh, "m_BindPose", None)
    return {"name": mesh.m_Name, "file": file, "bones": len(skin or ())}


def _save(array, out, stem, done):
    """Writes a picture once, whoever asks for the same pixels again."""
    from PIL import Image

    array = np.asarray(array, np.float32)
    pixels = (np.clip(array, 0, 1) * 255 + 0.5).astype(np.uint8)
    key = hashlib.sha1(pixels.tobytes() + str(pixels.shape).encode()).hexdigest()
    if key not in done:
        done[key] = f"textures/{stem}_{key[:10]}.png"  # two materials may share a name
        Image.fromarray(pixels).save(out / done[key], compress_level=1)
    return done[key]


def own_name(name, taken):
    """A name no other material has: pack.json finds materials by name, whatever the case."""
    out, k = name, 1
    while out.lower() in taken:
        k += 1
        out = f"{name}~{k}"
    taken.add(out.lower())
    return out


def _material(unity, pid, out, done, notes, taken):
    tree = unity.tree(pid)
    saved = tree["m_SavedProperties"]
    floats = dict(saved["m_Floats"])
    colors = {k: tuple(v[c] for c in "rgba") for k, v in saved["m_Colors"]}
    slots, textures = {}, {}
    saved_slots = {k for k, v in saved["m_TexEnvs"] if v["m_Texture"]["m_PathID"]}
    for name, value in saved["m_TexEnvs"]:
        found = unity.at(value["m_Texture"], "贴图")
        if found is not None and unity.objects[found].type.name == "Texture2D":
            slots[name] = found
            textures[name] = (found, tuple(value["m_Scale"].values()), tuple(value["m_Offset"].values()))
    shader = unity.at(tree["m_Shader"], "着色器")
    shader = unity.tree(shader)["m_ParsedForm"]["m_Name"] if shader is not None else ""
    name = own_name(tree["m_Name"], taken)
    how = recipe(shader, floats, colors, textures)
    info = {"name": name, "shader": shader, "kind": how["kind"], "two_sided": how["two_sided"], "files": {}}
    if how["kind"] == "sky":
        return info | {"floats": floats, "colors": colors}, None

    used = {}
    for role in ("base", "normal", "metal", "roughness", "occlusion", "alpha", "opacity"):
        if isinstance(how.get(role), tuple):
            used[role] = how[role][0]
    glow = how.get("emission")
    if glow:
        used["emission"] = glow["mask"][0] if "mask" in glow else glow["map"]
    tiles = {role: textures[slot][1] for role, slot in used.items()}
    for role, slot in used.items():
        if any(abs(v) > 1e-6 for v in textures[slot][2]):
            info.setdefault("offset", {})[role] = textures[slot][2]
        if how["uv"].get(slot):
            info.setdefault("uv", {})[role] = how["uv"][slot]
    if info.get("offset") or info.get("uv"):
        notes.append(f"{name}：贴图有偏移或用第二套 UV，scene.json 里有，pack.json 表达不了")

    if how["kind"] == "effect":
        info["effect"] = how["effect"]
        for layer in how["effect"]["layers"]:
            if layer["slot"]:
                pid = slots[layer["slot"]]
                layer["file"] = _save(unity.picture(pid), out, f"fx_{pid & 0xFFFFFFFF:08x}", done)
                layer["color"] = unity.tree(pid).get("m_ColorSpace", 1) == 1
        return info, None
    cooked = cook(how, {slot: unity.picture(slots[slot]) for slot in set(used.values())})
    for role, value in cooked.items():
        if isinstance(value, np.ndarray):
            info["files"][role] = _save(value, out, f"{_clean(name)}_{role}", done)
        else:
            info[role] = value
    if not how.get("base"):
        info["color"] = how["tint"]
    if "cutoff" in how:
        info["cutoff"] = how["cutoff"]
    info["tile"] = {r: t for r, t in tiles.items() if t != (1.0, 1.0)}
    line = (
        entry(name, info["files"], how, tiles, "_IVTexR" in saved_slots) if how["kind"] == "surface" else None
    )
    return info, line


def unpack(source, out, mood=None):
    source, out = Path(source), Path(out)
    if (out / "scene.json").exists():
        for old in [*(out / "meshes").glob("*.npz"), *(out / "textures").glob("*.png"), *out.glob("*.npz")]:
            old.unlink()  # our own files from the last run
    elif out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} 里已有别的东西，请换一个空文件夹")
    for part in ("meshes", "textures"):
        (out / part).mkdir(parents=True, exist_ok=True)
    files, about = bundles(source)
    nodes, materials, lines, lamps, notes, meshes = [], {}, [], [], [], []
    shadowless = [w.lower() for w in (mood or {}).get("rt_shadows", {}).get("exclude_casters", ())]
    done, taken = {}, set()
    for file, data in files:
        unity = Bundle(data)
        mesh_at, owner = {}, {}
        for pid in unity.kind("GameObject"):
            for part in unity.tree(pid)["m_Component"]:
                owner[part["component"]["m_PathID"]] = pid
        parts = {}
        for kind in ("Transform", "MeshFilter", "MeshRenderer", "SkinnedMeshRenderer"):
            for pid in unity.kind(kind):
                parts.setdefault(owner.get(pid), {})[kind] = pid

        def walk(pid, parent, above, shown, file=file, unity=unity, parts=parts, mesh_at=mesh_at):
            transform = unity.tree(pid)
            thing = transform["m_GameObject"]["m_PathID"]
            game = unity.tree(thing)
            here = above @ local_matrix(
                *(
                    tuple(transform[k].values())
                    for k in ("m_LocalPosition", "m_LocalRotation", "m_LocalScale")
                )
            )
            shown = shown and bool(game["m_IsActive"])
            node = {"name": game["m_Name"], "parent": parent, "matrix": to_blender(here).round(7).tolist()}
            own = parts[thing]
            renderer = own.get("MeshRenderer") or own.get("SkinnedMeshRenderer")
            if renderer:
                look = unity.tree(renderer)
                holder = unity.tree(own["MeshFilter"]) if "MeshFilter" in own else look
                mesh = unity.at(holder["m_Mesh"], "网格")
                if mesh is not None:
                    if mesh not in mesh_at:
                        mesh_at[mesh] = len(meshes)
                        meshes.append(_mesh(unity, mesh, out))
                        if meshes[-1]["bones"]:
                            notes.append(f"{meshes[-1]['name']}：有骨骼，只转了静止的形状")
                    used = [unity.at(m, "材质") for m in look["m_Materials"]]
                    for one in used:
                        if one is not None and (file, one) not in materials:
                            materials[file, one], line = _material(unity, one, out, done, notes, taken)
                            if line:
                                lines.append(line)
                    node |= {
                        "mesh": mesh_at[mesh],
                        "materials": [(file, one) for one in used],
                        "hidden": not (shown and look["m_Enabled"]),
                    }
                    if any(word in game["m_Name"].lower() for word in shadowless):
                        node["shadow"] = False
            index = len(nodes)
            nodes.append(node)
            for child in transform["m_Children"]:
                walk(child["m_PathID"], index, here, shown)

        for pid in unity.kind("Transform"):
            if not unity.tree(pid)["m_Father"]["m_PathID"]:
                walk(pid, None, np.eye(4), True)
        tables = [
            value["m_Texture"]["m_PathID"]
            for pid in unity.kind("Material")
            for slot, value in unity.tree(pid)["m_SavedProperties"]["m_TexEnvs"]
            if slot == "_SceneLightTable" and value["m_Texture"]["m_PathID"] in unity.objects
        ]
        for pid in dict.fromkeys(tables):
            lamps += light_table(unity.floats(pid))
        notes.extend(f"{file} 引用了包外的东西，没有转：{m}" for m in sorted(unity.missing))
        _backdrop(unity, out, notes, mood or {})
    for node in nodes:
        used = [materials[m] for m in node.get("materials", ()) if m[1] is not None]
        if len(used) == 1 and set(used[0]["files"]) == {"emission"} and not (out / "sky.npz").exists():
            data = np.load(out / meshes[node["mesh"]]["file"])
            from PIL import Image

            picture = Image.open(out / used[0]["files"]["emission"]).convert("RGB")
            picture = np.asarray(picture, np.float32) / 255
            turned = np.asarray(node["matrix"])
            places = data["co"] @ turned[:3, :3].T
            sky = dome(places, data["uv0"], linear(picture) * used[0]["emission_strength"])
            if sky is not None:
                np.savez(out / "sky.npz", sky=sky)
                used[0]["kind"] = "sky"
                lines = [line for line in lines if line["match"] != used[0]["name"]]
    order = {pid: k for k, pid in enumerate(materials)}
    for node in nodes:
        if "materials" in node:
            node["materials"] = [order.get(pid) for pid in node["materials"]]
    scene = {
        "format": FORMAT[0],
        "version": FORMAT[1],
        "source": source.name,
        "about": about,
        "nodes": nodes,
        "meshes": meshes,
        "materials": list(materials.values()),
        "lights": lamps,
        "notes": notes,
    }
    (out / "scene.json").write_text(json.dumps(scene, ensure_ascii=False, indent=1), encoding="utf-8")
    if lines:
        pack = {"format": "mrelay-toon-pack", "version": 1, "materials": lines}
        (out / "pack.json").write_text(json.dumps(pack, ensure_ascii=False, indent=1), encoding="utf-8")
    return scene


def _backdrop(unity, out, notes, mood):
    """What lights the scene besides its lamps: the sky, and the light baked into a grid of the space."""
    from PIL import Image

    def saved(pid):
        sheet = unity.tree(pid)["m_SavedProperties"]
        slots = {k: v["m_Texture"]["m_PathID"] for k, v in sheet["m_TexEnvs"]}
        values = {k: [v[c] for c in "rgba"] for k, v in sheet["m_Colors"]}
        return {k: p for k, p in slots.items() if p in unity.objects}, values, dict(sheet["m_Floats"])

    looks = [saved(pid) for pid in unity.kind("Material")]
    for slots, values, floats in looks:
        if "_SkyViewLutHall" in slots and not (out / "sky.npz").exists():
            grid = unity.floats(
                slots["_SkyViewLutWindow" if mood.get("_EFProfileBlend") else "_SkyViewLutHall"]
            )
            hills = [
                unity.picture(slots[k], 4096).copy() for k in ("_FarViewTex", "_FarViewAlbedo") if k in slots
            ]
            for h in hills:
                h[..., :3] = linear(h[..., :3])
            clouds = unity.picture(slots["_CloudTexture"]).copy() if "_CloudTexture" in slots else None
            if clouds is not None:
                clouds[..., :3] = linear(clouds[..., :3])
            scale = values.get("_FarViewScale", [1.0])[0]
            sky = panorama(
                np.nan_to_num(grid.astype(np.float32)),
                clouds,
                hills if len(hills) == 2 else None,
                np.asarray(mood.get("_EFSunColor", (1, 1, 1))[:3]) / scale,
                np.asarray(mood.get("_EFFarAmbient", (0.1, 0.1, 0.1))[:3]) / scale,
                mood.get("_EFCloudTint", (1, 1, 1, 1)),
                1 - mood.get("_EFCloudFlow", (0, 0, 0, 0))[3] * 0.0028,
                values.get("_FarViewRange"),
            )
            np.savez(out / "sky.npz", sky=sky)
            if not mood:
                notes.append("没给天气数值（--mood），天空的云和远山用了默认的光")
        if (
            "_IVTexR" in slots
            and not (out / "baked.npz").exists()
            and floats.get("_UseIrradianceVolume", 1) > 0.5
        ):
            grids = []
            for k in "RGB":
                tree = unity.objects[slots[f"_IVTex{k}"]].read_typetree()
                if tree["m_Format"] != 48:
                    notes.append(f"烘好的光是没见过的格式 {tree['m_Format']}，没有转")
                    break
                size = (tree["m_Depth"], tree["m_Height"], tree["m_Width"], 4)
                grids.append(np.frombuffer(bytes(tree["image data"]), "<f2").reshape(size))
            else:
                start, inverse = values["_IVOrigin"][:3], values["_IVInvSize"][:3]
                gain = floats.get("_IVDiffuseScale", 1.0)
                np.savez(out / "baked.npz", light=np.stack(grids), start=start, inverse=inverse, gain=gain)
        if "_GradeLutTex" in slots and not (out / "textures/grade.png").exists():
            table = unity.picture(slots["_GradeLutTex"])[..., :3]
            if unity.tree(slots["_GradeLutTex"]).get("m_ColorSpace", 1) != 1:  # kept the way pictures are
                table = np.where(
                    table <= 0.0031308, table * 12.92, 1.055 * np.maximum(table, 0) ** (1 / 2.4) - 0.055
                )
            pixels = (table * 255 + 0.5).astype(np.uint8)
            Image.fromarray(pixels).save(out / "textures/grade.png")


def read_mood(text):
    """scene_xxx.json, or scene_xxx.json:profile. Told apart by the end: to Windows the second exists too."""
    file, profile = (text, "") if text.lower().endswith(".json") else text.rsplit(":", 1)
    mood = json.loads(Path(file).read_text(encoding="utf-8"))
    if "profiles" in mood and profile not in mood["profiles"]:
        raise SystemExit("--mood 要写明用哪一套：" + "，".join(f"{file}:{p}" for p in mood["profiles"]))
    return mood | (mood["profiles"][profile] if profile else {})


def main():
    parser = argparse.ArgumentParser(prog="unity_unpack.py", description=__doc__)
    parser.add_argument("source", type=Path, help="the .zipmod or .unity3d")
    parser.add_argument("out", type=Path, help="an empty folder, or one this tool filled before")
    parser.add_argument(
        "--mood", help="numbers of a TalosShader scene: scene_xxx.json, or scene_xxx.json:profile"
    )
    args = parser.parse_args()
    mood = None
    if args.mood:
        mood = read_mood(args.mood)
    scene = unpack(args.source, args.out, mood)
    kinds = [m["kind"] for m in scene["materials"]]
    drawn = sum("mesh" in n for n in scene["nodes"])
    print(f"{drawn} 个物体，{len(scene['meshes'])} 个网格，{len(scene['lights'])} 盏灯")
    print("材质：" + "，".join(f"{k} {kinds.count(k)}" for k in dict.fromkeys(kinds)))
    for note in scene["notes"]:
        print("注意：" + note)


if __name__ == "__main__":
    main()

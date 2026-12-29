# SPDX-License-Identifier: GPL-3.0-only
"""Pure delivery logic: manifests, PSD and EXR byte layouts, USD inspection and composition."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MANIFEST = "manifest.json"
USD_FORMATS = ("usd", "usda", "usdc", "usdz")
COMPOSE_KINDS = ("REFERENCE", "PAYLOAD", "VARIANT")
PASS_KEYS = ("Combined.", "Depth.", "Normal.", "Diffuse Color.")
EXCHANGE_SPECS: dict[str, dict[str, str]] = {
    "UE": {"suffix": "fbx", "up": "Z", "forward": "-Y", "units": "FBX metadata"},
    "Maya": {"suffix": "fbx", "up": "Y", "forward": "-Z", "units": "FBX metadata"},
    "Houdini": {"suffix": "obj", "up": "Y", "forward": "-Z", "units": "metres"},
    "Live2D": {"suffix": "psd"},
}
MAX_PSD_BYTES = 2**31


def file_digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            value.update(chunk)
    return value.hexdigest()


def inventory(folder: Path) -> list[dict[str, Any]]:
    return [
        {"path": p.relative_to(folder).as_posix(), "bytes": p.stat().st_size, "sha256": file_digest(p)}
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.name != MANIFEST
    ]


def write_manifest(folder: Path, info: dict[str, Any]) -> None:
    body = dict(info, files=inventory(folder))
    (folder / MANIFEST).write_text(json.dumps(body, indent=2, ensure_ascii=False), encoding="utf8")


def read_back(folder: Path) -> dict[str, Any]:
    """Re-read manifest.json and require the listed files to match the folder exactly."""
    manifest = json.loads((folder / MANIFEST).read_text(encoding="utf8"))
    listed = manifest.get("files")
    if not isinstance(listed, list):
        raise ValueError("manifest.json 缺少文件清单")
    if inventory(folder) != listed:
        raise ValueError("manifest.json 与目录内容不一致")
    return manifest


@dataclass(frozen=True)
class Layer:
    name: str
    canvas: tuple[int, int]
    bounds: tuple[int, int, int, int]  # top, left, bottom, right; origin top-left
    rgba: bytes  # interleaved 8-bit RGBA, cropped to bounds


def _sort_key(layer: Layer) -> tuple[str, str]:
    return (layer.name.casefold(), layer.name)


def _record(name: str, bounds: tuple[int, int, int, int]) -> bytes:
    # PSD record layout adapted 2026-12-14 from Tripo InfHeartOS src/studio/image_edit/psd.py (GPL-3.0).
    y0, x0, y1, x1 = bounds
    size = (y1 - y0) * (x1 - x0)
    pascal = name.encode("mac_roman", "replace")[:255]
    meta = bytes([len(pascal)]) + pascal
    meta += bytes(-len(meta) % 4)
    text = name.encode("utf-16-be")
    unicode_name = struct.pack(">I", len(text) // 2) + text
    unicode_name += bytes(-len(unicode_name) % 4)
    extra = bytes(8) + meta + b"8BIMluni" + struct.pack(">I", len(unicode_name)) + unicode_name
    return (
        struct.pack(">iiiiH", *bounds, 4)
        + b"".join(struct.pack(">hI", c, size + 2) for c in (-1, 0, 1, 2))
        + b"8BIMnorm"
        + struct.pack(">BBBBI", 255, 0, 8, 0, len(extra))
        + extra
    )


def _check_layers(width: int, height: int, layers: list[Layer]) -> None:
    if not layers:
        raise ValueError("没有可写入的图层")
    for layer in layers:
        top, left, bottom, right = layer.bounds
        if tuple(layer.canvas) != (width, height):
            raise ValueError(f"{layer.name} 的画幅与 PSD 画布不一致")
        if not (0 <= top < bottom <= height and 0 <= left < right <= width):
            raise ValueError(f"{layer.name} 的边界超出画布")
        if len(layer.rgba) != (bottom - top) * (right - left) * 4:
            raise ValueError(f"{layer.name} 的像素数据长度错误")


def _composite(width: int, height: int, ordered: list[Layer]) -> tuple[bytes, bytes, bytes, bytes]:
    """Over-composite bottom to top with premultiplied colour; return straight R, G, B, A planes."""
    acc = [0.0] * (width * height * 4)
    for layer in ordered:
        top, left, bottom, right = layer.bounds
        span = right - left
        src = layer.rgba
        for y in range(top, bottom):
            for x in range(left, right):
                s = ((y - top) * span + (x - left)) * 4
                sa = src[s + 3] / 255.0
                if sa == 0.0:
                    continue
                d = (y * width + x) * 4
                inv = 1.0 - sa
                acc[d] = acc[d] * inv + src[s] / 255.0 * sa
                acc[d + 1] = acc[d + 1] * inv + src[s + 1] / 255.0 * sa
                acc[d + 2] = acc[d + 2] * inv + src[s + 2] / 255.0 * sa
                acc[d + 3] = acc[d + 3] * inv + sa
    planes = []
    for c in range(4):
        out = bytearray(width * height)
        for i in range(width * height):
            d = i * 4
            alpha = acc[d + 3]
            value = acc[d + c] if c == 3 else acc[d + c] / max(alpha, 1e-8)
            out[i] = round(min(max(value, 0.0), 1.0) * 255)
        planes.append(bytes(out))
    return planes[0], planes[1], planes[2], planes[3]


def write_psd(path: Path, width: int, height: int, layers: list[Layer]) -> list[str]:
    """Write a flat RGB PSD with transparent layers, bottom to top by name. Returns names bottom first."""
    _check_layers(width, height, layers)
    ordered = sorted(layers, key=_sort_key)
    records = [_record(layer.name, layer.bounds) for layer in ordered]
    total = 2 + sum(len(row) for row in records)
    total += sum(
        4 * ((bottom - top) * (right - left) + 2)
        for top, left, bottom, right in (layer.bounds for layer in ordered)
    )
    if total + width * height * 4 + 128 >= MAX_PSD_BYTES:
        raise ValueError("PSD 超过 2 GiB，请降低分辨率或分批导出。各层 PNG 已保留")
    with path.open("xb") as out:
        out.write(struct.pack(">4sH6xHIIHH", b"8BPS", 1, 4, height, width, 8, 3))
        out.write(struct.pack(">IIIIh", 0, 0, total + 8, total, -len(ordered)))
        out.writelines(records)
        for layer in ordered:
            top, left, bottom, right = layer.bounds
            count = (bottom - top) * (right - left)
            for channel in (3, 0, 1, 2):
                out.write(b"\0\0")
                out.write(layer.rgba[channel::4][:count])
        out.write(bytes(6))
        for plane in _composite(width, height, ordered):
            out.write(plane)
    return [layer.name for layer in ordered]


def exr_channels(path: Path) -> dict[str, str]:
    """Inspect each part of a single- or multipart OpenEXR without decoding pixels."""

    def string(stream: Any) -> str:
        result = bytearray()
        for _ in range(256):
            byte = stream.read(1)
            if not byte:
                break
            if byte == b"\x00":
                return result.decode("utf8")
            result.extend(byte)
        raise ValueError("EXR 属性名无效")

    with Path(path).open("rb") as stream:
        if stream.read(4) != b"\x76\x2f\x31\x01":
            raise ValueError("文件不是 OpenEXR")
        (version,) = struct.unpack("<I", stream.read(4))
        result: dict[str, str] = {}
        while True:
            name = string(stream)
            if not name:
                break
            while name:
                kind = string(stream)
                (size,) = struct.unpack("<I", stream.read(4))
                end = stream.tell() + size
                if name == "channels" and kind == "chlist":
                    while stream.tell() < end:
                        channel = string(stream)
                        if not channel:
                            break
                        (pixel_type,) = struct.unpack("<I12x", stream.read(16))
                        result[channel] = {0: "UINT", 1: "HALF", 2: "FLOAT"}[pixel_type]
                stream.seek(end)
                name = string(stream)
            if not (version & 0x1000):
                break
    if not result:
        raise ValueError("未找到 EXR 通道清单")
    return result


def missing_passes(channels: dict[str, str]) -> list[str]:
    return [key for key in PASS_KEYS if not any(("." + key) in c for c in channels)]


def inspect_usd(path: Path) -> dict[str, Any]:
    """Inspect the authored stage, not the Blender source object list."""
    from pxr import Usd, UsdGeom

    stage = Usd.Stage.Open(str(path))
    if not stage:
        raise ValueError("无法重新打开 USD 文件")
    types: Counter[str] = Counter()
    instances = sampled = 0
    for prim in stage.Traverse():
        types[prim.GetTypeName() or "Untyped"] += 1
        instances += int(prim.IsInstance())
        sampled += sum(attr.GetNumTimeSamples() > 1 for attr in prim.GetAttributes())
    prototype_types = Counter(
        prim.GetTypeName() or "Untyped"
        for prototype in stage.GetPrototypes()
        for prim in Usd.PrimRange(prototype)
        if prim != prototype
    )
    if not types:
        raise ValueError("USD 场景为空，请检查选择和渲染可见性")
    return dict(
        prim_types=dict(types),
        prototype_types=dict(prototype_types),
        instances=instances,
        animated_attributes=sampled,
        start=stage.GetStartTimeCode(),
        end=stage.GetEndTimeCode(),
        time_codes_per_second=stage.GetTimeCodesPerSecond(),
        up_axis=str(UsdGeom.GetStageUpAxis(stage)),
        metres_per_unit=UsdGeom.GetStageMetersPerUnit(stage),
    )


def relative(path: Path, directory: Path) -> str:
    try:
        return Path(os.path.relpath(path, directory)).as_posix()
    except ValueError:
        return Path(path).resolve().as_posix()


def opened(file: Path):
    from pxr import Usd

    path = Path(file).resolve()
    if not path.is_file() or path.suffix.lower() not in {f".{f}" for f in USD_FORMATS}:
        raise ValueError("请选择 USD 文件")
    stage = Usd.Stage.Open(str(path))
    if not stage:
        raise ValueError("无法读取场景")
    return stage


def describe(path: Path) -> dict[str, Any]:
    from pxr import UsdGeom

    stage = opened(path)
    prim = stage.GetDefaultPrim()
    return dict(
        default=str(prim.GetPath()) if prim else "",
        roots=[str(x.GetPath()) for x in stage.GetPseudoRoot().GetChildren()],
        axis=str(UsdGeom.GetStageUpAxis(stage)),
        meters=UsdGeom.GetStageMetersPerUnit(stage),
        frames=[stage.GetStartTimeCode(), stage.GetEndTimeCode()],
        fps=stage.GetTimeCodesPerSecond(),
        types=dict(Counter(str(p.GetTypeName()) or "Untyped" for p in stage.Traverse())),
        layers=[
            relative(layer.realPath, Path(path).parent) for layer in stage.GetUsedLayers() if layer.realPath
        ],
        variants={
            str(p.GetPath()): {k: p.GetVariantSet(k).GetVariantNames() for k in p.GetVariantSets().GetNames()}
            for p in stage.Traverse()
            if p.GetVariantSets().GetNames()
        },
        errors=[str(e) for e in stage.GetCompositionErrors()],
    )


def compose(directory: Path, source: Path, second: Path | None, kind: str) -> Path:
    from pxr import Usd, UsdGeom

    if kind not in COMPOSE_KINDS:
        raise ValueError("未知组合类型")
    paths = [Path(source).resolve()]
    if second is not None:
        paths.append(Path(second).resolve())
    if kind == "VARIANT" and len(paths) != 2:
        raise ValueError("变体需要两份资产")
    stages = [opened(f) for f in paths]
    meta = [
        (UsdGeom.GetStageUpAxis(s), UsdGeom.GetStageMetersPerUnit(s), s.GetTimeCodesPerSecond())
        for s in stages
    ]
    if meta[0] != meta[-1]:
        raise ValueError("请先统一资产上轴、长度单位和时间码速率")
    if any(s.GetCompositionErrors() for s in stages):
        raise ValueError("输入存在无法解析的引用")
    directory.mkdir(parents=True, exist_ok=False)
    target = directory / "Shot.usda"
    base = Usd.Stage.CreateNew(str(directory / "Assembly.usda"))
    root = UsdGeom.Xform.Define(base, "/World").GetPrim()
    base.SetDefaultPrim(root)

    def settings(stage) -> None:
        UsdGeom.SetStageUpAxis(stage, meta[0][0])
        UsdGeom.SetStageMetersPerUnit(stage, meta[0][1])
        stage.SetTimeCodesPerSecond(meta[0][2])
        stage.SetFramesPerSecond(stages[0].GetFramesPerSecond())
        timed = [s for s in stages if s.HasAuthoredTimeCodeRange()]
        if timed:
            stage.SetStartTimeCode(min(s.GetStartTimeCode() for s in timed))
            stage.SetEndTimeCode(max(s.GetEndTimeCode() for s in timed))

    settings(base)

    def link(i: int, label: str) -> None:
        s = stages[i]
        prim = s.GetDefaultPrim()
        children = [prim] if prim else list(s.GetPseudoRoot().GetChildren())
        if not children:
            raise ValueError("资产中没有可引用的根节点")
        for child in children:
            name = "/World/" + label + ("/" + child.GetName() if len(children) > 1 else "")
            p = base.DefinePrim(name)
            asset = relative(paths[i], directory)
            if kind == "PAYLOAD":
                p.GetPayloads().AddPayload(asset, child.GetPath())
            else:
                p.GetReferences().AddReference(asset, child.GetPath())

    if kind == "VARIANT":
        choices = root.GetVariantSets().AddVariantSet("design")
        for i, key in enumerate(("A", "B")):
            choices.AddVariant(key)
            choices.SetVariantSelection(key)
            with choices.GetVariantEditContext():
                link(i, "Asset")
        choices.SetVariantSelection("A")
    else:
        for i in range(len(paths)):
            link(i, "Asset_" + str(i + 1))
    base.GetRootLayer().Save()
    stage = Usd.Stage.CreateNew(str(target))
    stage.GetRootLayer().subLayerPaths = ["./Assembly.usda"]
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    settings(stage)
    stage.GetRootLayer().Save()
    report = describe(target)
    (directory / "stage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")
    if report["errors"]:
        raise ValueError("组合存在错误，请查看 stage.json")
    return target


def select_variant(shot: Path, usd_dir: Path, choice: str) -> None:
    if shot.name != "Shot.usda" or not shot.resolve().is_relative_to(usd_dir.resolve()):
        raise ValueError("仅修改本项目生成的镜头层")
    scene = opened(shot)
    variants = scene.GetPrimAtPath("/World").GetVariantSet("design")
    if choice not in variants.GetVariantNames():
        raise ValueError("当前组合没有此变体")
    scene.SetEditTarget(scene.GetRootLayer())
    variants.SetVariantSelection(choice)
    scene.GetRootLayer().Save()


def share_blend_shapes(path: Path) -> None:
    """Give one expression one name on every mesh.

    Blender numbers a shape key that several meshes have (jawOpen, jawOpen2, ...), and an engine then
    sees separate expressions. The BlendShape prims keep the plain name, so the names come from there.
    """
    from pxr import Usd, UsdSkel

    stage = Usd.Stage.Open(str(path))
    plain: dict[str, str] = {}
    for prim in stage.Traverse():
        binding = UsdSkel.BindingAPI(prim)
        names = binding.GetBlendShapesAttr().Get()
        if not names:
            continue
        targets = [t.name for t in binding.GetBlendShapeTargetsRel().GetTargets()]
        plain.update(zip(names, targets, strict=True))
        binding.GetBlendShapesAttr().Set(targets)
    for prim in stage.Traverse():
        if not prim.IsA(UsdSkel.Animation):
            continue
        animation = UsdSkel.Animation(prim)
        names = [plain.get(n, n) for n in animation.GetBlendShapesAttr().Get() or []]
        if not names:
            continue
        first = [names.index(n) for n in dict.fromkeys(names)]
        weights = animation.GetBlendShapeWeightsAttr()
        for time in weights.GetTimeSamples() or [Usd.TimeCode.Default()]:
            if values := weights.Get(time):
                weights.Set([values[i] for i in first], time)
        animation.GetBlendShapesAttr().Set([names[i] for i in first])
    stage.GetRootLayer().Save()

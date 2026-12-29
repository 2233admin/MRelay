import json
import random
import struct

import pytest
from delivery import logic
from delivery.logic import Layer

NAMES = ["b", "A", "c layer", "中文", "Z", "dup", "a", "Édition", "10", "02"]


def random_layers(rng: random.Random, width: int, height: int) -> list[Layer]:
    layers = []
    for name in rng.sample(NAMES, rng.randint(1, 4)):
        top = rng.randrange(height)
        bottom = rng.randint(top + 1, height)
        left = rng.randrange(width)
        right = rng.randint(left + 1, width)
        count = (bottom - top) * (right - left) * 4
        rgba = bytes(rng.randrange(256) for _ in range(count))
        layers.append(Layer(name, (width, height), (top, left, bottom, right), rgba))
    return layers


def parse_psd(data: bytes):
    _, _, channels, height, width, _, _ = struct.unpack_from(">4sH6xHIIHH", data, 0)
    pos = 26
    for _ in range(2):
        (length,) = struct.unpack_from(">I", data, pos)
        pos += 4 + length
    pos += 4
    (info_len,) = struct.unpack_from(">I", data, pos)
    info_end = pos + 4 + info_len
    (count,) = struct.unpack_from(">h", data, pos + 4)
    pos += 6
    records = []
    for _ in range(abs(count)):
        top, left, bottom, right, nch = struct.unpack_from(">iiiiH", data, pos)
        pos += 18
        infos = []
        for _ in range(nch):
            cid, size = struct.unpack_from(">hI", data, pos)
            pos += 6
            infos.append((cid, size))
        assert data[pos : pos + 8] == b"8BIMnorm"
        pos += 8
        (extra_len,) = struct.unpack_from(">I", data, pos + 4)
        pos += 8
        extra = data[pos : pos + extra_len]
        pos += extra_len
        idx = extra.index(b"8BIMluni")
        (block_len,) = struct.unpack_from(">I", extra, idx + 8)
        block = extra[idx + 12 : idx + 12 + block_len]
        (chars,) = struct.unpack_from(">I", block, 0)
        name = block[4 : 4 + 2 * chars].decode("utf-16-be")
        records.append(dict(bounds=(top, left, bottom, right), infos=infos, name=name))
    planes = {}
    for rec in records:
        count_px = (rec["bounds"][2] - rec["bounds"][0]) * (rec["bounds"][3] - rec["bounds"][1])
        for cid, size in rec["infos"]:
            assert data[pos : pos + 2] == bytes(2)
            planes.setdefault(rec["name"], {})[cid] = data[pos + 2 : pos + size]
            assert size - 2 == count_px
            pos += size
    assert pos == info_end
    merged = data[pos + 6 :]
    assert len(merged) == 4 * width * height
    return dict(width=width, height=height, channels=channels, records=records, planes=planes, merged=merged)


@pytest.mark.parametrize("seed", range(25))
def test_psd_layer_order_size_and_alpha(tmp_path, seed):
    rng = random.Random(seed)
    width, height = rng.randint(1, 10), rng.randint(1, 10)
    layers = random_layers(rng, width, height)
    path = tmp_path / "Artwork.psd"
    order = logic.write_psd(path, width, height, layers)
    assert order == [layer.name for layer in sorted(layers, key=lambda x: (x.name.casefold(), x.name))]
    parsed = parse_psd(path.read_bytes())
    assert (parsed["width"], parsed["height"], parsed["channels"]) == (width, height, 4)
    assert [r["name"] for r in parsed["records"]] == order
    for layer in layers:
        top, left, bottom, right = layer.bounds
        rec = next(r for r in parsed["records"] if r["name"] == layer.name)
        assert rec["bounds"] == layer.bounds
        planes = parsed["planes"][layer.name]
        pixels = (bottom - top) * (right - left)
        alpha = bytes(layer.rgba[3::4])
        assert planes[-1] == alpha
        for c, cid in enumerate((0, 1, 2)):
            assert planes[cid] == bytes(layer.rgba[c::4])
        assert len(alpha) == pixels


def test_psd_opaque_top_layer_defines_merged_colour(tmp_path):
    base = Layer("a", (4, 3), (0, 0, 3, 4), bytes([9, 9, 9, 255]) * 12)
    top = Layer("z", (4, 3), (0, 0, 3, 4), bytes([200, 100, 50, 255]) * 12)
    logic.write_psd(tmp_path / "p.psd", 4, 3, [top, base])
    merged = parse_psd((tmp_path / "p.psd").read_bytes())["merged"]
    planes = [merged[i * 12 : (i + 1) * 12] for i in range(4)]
    assert planes[0] == bytes([200]) * 12
    assert planes[1] == bytes([100]) * 12
    assert planes[2] == bytes([50]) * 12
    assert planes[3] == bytes([255]) * 12


def test_psd_rejects_layer_with_other_canvas(tmp_path):
    layer = Layer("a", (5, 4), (0, 0, 1, 1), bytes(4))
    with pytest.raises(ValueError, match="画幅"):
        logic.write_psd(tmp_path / "p.psd", 4, 4, [layer])
    assert not (tmp_path / "p.psd").exists()


@pytest.mark.parametrize("bounds", [(0, 0, 0, 1), (0, 0, 5, 1), (0, 3, 1, 9)])
def test_psd_rejects_bounds_outside_canvas(tmp_path, bounds):
    layer = Layer("a", (4, 4), bounds, bytes(4 * (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])))
    with pytest.raises(ValueError):
        logic.write_psd(tmp_path / "p.psd", 4, 4, [layer])


def test_psd_rejects_wrong_pixel_length(tmp_path):
    with pytest.raises(ValueError, match="像素"):
        logic.write_psd(tmp_path / "p.psd", 2, 2, [Layer("a", (2, 2), (0, 0, 2, 2), bytes(3))])


def test_manifest_read_back_detects_tampering(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "Scene.usda").write_text("#usda 1.0\n", encoding="utf8")
    (tmp_path / "sub" / "tex.png").write_bytes(b"\x89PNG")
    logic.write_manifest(tmp_path, {"version": 1, "file": "Scene.usda"})
    manifest = logic.read_back(tmp_path)
    assert sorted(f["path"] for f in manifest["files"]) == ["Scene.usda", "sub/tex.png"]

    (tmp_path / "sub" / "tex.png").write_bytes(b"changed")
    with pytest.raises(ValueError):
        logic.read_back(tmp_path)
    (tmp_path / "sub" / "tex.png").write_bytes(b"\x89PNG")
    (tmp_path / "extra.txt").write_text("x", encoding="utf8")
    with pytest.raises(ValueError):
        logic.read_back(tmp_path)
    (tmp_path / "extra.txt").unlink()
    (tmp_path / "Scene.usda").unlink()
    with pytest.raises(ValueError):
        logic.read_back(tmp_path)


def test_manifest_requires_file_list(tmp_path):
    (tmp_path / "manifest.json").write_text(json.dumps({"version": 1}), encoding="utf8")
    with pytest.raises(ValueError, match="文件清单"):
        logic.read_back(tmp_path)


def exr_bytes(parts: list[dict[str, int]]) -> bytes:
    def text(value: str) -> bytes:
        return value.encode() + b"\0"

    headers = b""
    for channels in parts:
        chlist = b"".join(text(name) + struct.pack("<I12x", kind) for name, kind in channels.items()) + b"\0"
        attribute = text("channels") + text("chlist") + struct.pack("<I", len(chlist)) + chlist
        headers += attribute + b"\0"
    multipart = len(parts) > 1
    version = 2 | (0x1000 if multipart else 0)
    return b"\x76\x2f\x31\x01" + struct.pack("<I", version) + headers + (b"\0" if multipart else b"")


def test_exr_channels_read_without_decoding(tmp_path):
    path = tmp_path / "Render.exr"
    path.write_bytes(exr_bytes([{"ViewLayer.Combined.R": 1, "ViewLayer.Depth.Z": 2}]))
    assert logic.exr_channels(path) == {"ViewLayer.Combined.R": "HALF", "ViewLayer.Depth.Z": "FLOAT"}
    path.write_bytes(exr_bytes([{"ViewLayer.Combined.R": 0}, {"Pass.Normal.X": 2}]))
    assert logic.exr_channels(path) == {"ViewLayer.Combined.R": "UINT", "Pass.Normal.X": "FLOAT"}


def test_exr_rejects_non_exr_and_empty(tmp_path):
    path = tmp_path / "x.exr"
    path.write_bytes(b"PNG!")
    with pytest.raises(ValueError, match="OpenEXR"):
        logic.exr_channels(path)
    path.write_bytes(b"\x76\x2f\x31\x01" + struct.pack("<I", 2) + b"\0")
    with pytest.raises(ValueError, match="通道"):
        logic.exr_channels(path)


def test_missing_passes():
    full = {
        f"ViewLayer.{k}{c}": "HALF"
        for k, c in [("Combined.", "R"), ("Depth.", "Z"), ("Normal.", "X"), ("Diffuse Color.", "R")]
    }
    assert logic.missing_passes(full) == []
    assert logic.missing_passes({"ViewLayer.Combined.R": "HALF"}) == ["Depth.", "Normal.", "Diffuse Color."]


def test_exchange_specs_cover_every_target():
    assert set(logic.EXCHANGE_SPECS) == {"UE", "Maya", "Houdini", "Live2D"}
    assert logic.EXCHANGE_SPECS["UE"]["up"] == "Z" and logic.EXCHANGE_SPECS["UE"]["forward"] == "-Y"
    assert logic.EXCHANGE_SPECS["Houdini"]["suffix"] == "obj"


def test_shared_expressions_get_one_name(tmp_path):
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdSkel

    path = tmp_path / "face.usda"
    stage = Usd.Stage.CreateNew(str(path))
    for mesh, names in {"Head": ["blinkL", "jawOpen"], "Teeth": ["jawOpen2"]}.items():
        prim = UsdGeom.Mesh.Define(stage, f"/Root/{mesh}").GetPrim()
        shapes = [UsdSkel.BlendShape.Define(stage, f"/Root/{mesh}/{n.rstrip('2')}").GetPath() for n in names]
        binding = UsdSkel.BindingAPI.Apply(prim)
        binding.CreateBlendShapesAttr(names)
        binding.CreateBlendShapeTargetsRel().SetTargets(shapes)
    animation = UsdSkel.Animation.Define(stage, "/Root/Anim")
    animation.CreateBlendShapesAttr(["jawOpen2", "blinkL", "jawOpen"])
    weights = animation.CreateBlendShapeWeightsAttr()
    for time, jaw in ((1, 0.0), (2, 0.5)):
        weights.Set([jaw, 0.25, jaw], time)
    stage.GetRootLayer().Save()
    del stage, animation, weights, binding, prim

    logic.share_blend_shapes(path)
    done = Usd.Stage.Open(str(path))
    for mesh, names in {"Head": ["blinkL", "jawOpen"], "Teeth": ["jawOpen"]}.items():
        assert (
            list(UsdSkel.BindingAPI(done.GetPrimAtPath(f"/Root/{mesh}")).GetBlendShapesAttr().Get()) == names
        )
    animation = UsdSkel.Animation(done.GetPrimAtPath("/Root/Anim"))
    assert list(animation.GetBlendShapesAttr().Get()) == ["jawOpen", "blinkL"]
    assert list(animation.GetBlendShapeWeightsAttr().Get(2)) == [0.5, 0.25]

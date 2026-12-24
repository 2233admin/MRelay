import copy
import json

import pytest

from mrelay.generation import logic

BUILDERS = [
    lambda: logic.text_to_image("m.safetensors", "a cube", "", 512, 512, 1, 20),
    lambda: logic.inpaint("m.safetensors", "src.png", "mask.png", "x", "", 0.5, 1, 20),
    lambda: logic.image_to_video("svd.safetensors", "src.png", 512, 512, 14, 6, 1, 20),
    lambda: logic.image_to_glb("hy.safetensors", "src.png", 1, 20, 192),
]


@pytest.mark.parametrize("build", BUILDERS)
def test_fixed_templates_pass_validation(build):
    graph = build()
    assert logic.validate_workflow(graph) == graph
    assert {n["class_type"] for n in graph.values()} <= logic.ALLOWED_NODES


def test_unknown_node_rejected():
    graph = {"1": {"class_type": "PythonScript", "inputs": {"code": "import os"}}}
    with pytest.raises(logic.GenerationError, match="白名单"):
        logic.validate_workflow(graph)


def test_dangling_link_rejected():
    graph = logic.text_to_image("m", "a", "", 512, 512, 1, 20)
    graph["7"]["inputs"]["model"] = ["99", 0]
    with pytest.raises(logic.GenerationError, match="连接"):
        logic.validate_workflow(graph)


@pytest.mark.parametrize("name", ["../etc/passwd", "a/b.png", ""])
def test_load_image_name_must_be_plain(name):
    graph = logic.image_to_glb("hy", "src.png", 1, 20, 192)
    graph["2"]["inputs"]["image"] = name
    with pytest.raises(logic.GenerationError):
        logic.validate_workflow(graph)


def test_bad_values_rejected():
    graph = logic.text_to_image("m", "a", "", 512, 512, 1, 20)
    graph["5"]["inputs"]["width"] = float("nan")
    with pytest.raises(logic.GenerationError):
        logic.validate_workflow(graph)
    with pytest.raises(logic.GenerationError):
        logic.validate_workflow({"1": {"class_type": "SaveImage", "inputs": {"x": {"nested": 1}}}})
    with pytest.raises(logic.GenerationError):
        logic.validate_workflow({})


def test_too_many_nodes_rejected():
    graph = {str(i): {"class_type": "VAEDecode", "inputs": {}} for i in range(logic.MAX_NODES + 1)}
    with pytest.raises(logic.GenerationError):
        logic.validate_workflow(graph)


def test_size_must_be_multiple_of_eight():
    with pytest.raises(logic.GenerationError, match="8"):
        logic.text_to_image("m", "a", "", 510, 512, 1, 20)


def test_validation_does_not_mutate_input():
    graph = logic.text_to_image("m", "a", "", 512, 512, 1, 20)
    snapshot = copy.deepcopy(graph)
    logic.validate_workflow(graph)
    assert graph == snapshot


def test_sniff_checks_magic_bytes():
    assert logic.sniff(b"\x89PNG\r\n\x1a\n" + b"0" * 8, ".png") == "image/png"
    assert logic.sniff(b"\xff\xd8\xff\xe0", ".jpg") == "image/jpeg"
    assert logic.sniff(b"RIFF\x00\x00\x00\x00WEBPVP8 ", ".webp") == "image/webp"
    with pytest.raises(logic.GenerationError):
        logic.sniff(b"#!/bin/sh\n", ".png")
    with pytest.raises(logic.GenerationError):
        logic.sniff(b"\x89PNG\r\n\x1a\n", ".exe")


def test_glb_header_and_length():
    body = b"glTF" + (2).to_bytes(4, "little") + (20).to_bytes(4, "little") + b"\0" * 8
    assert logic.is_glb(body)
    assert not logic.is_glb(body + b"x")
    assert not logic.is_glb(b"glTF\x01\x00\x00\x00" + body[8:])


def test_multipart_body_and_filename_check():
    body, ctype = logic.multipart("image", "a_1.png", b"DATA", "image/png")
    boundary = ctype.split("boundary=")[1]
    assert body.startswith(f"--{boundary}\r\n".encode()) and b"DATA" in body
    assert body.endswith(f"\r\n--{boundary}--\r\n".encode())
    with pytest.raises(logic.GenerationError):
        logic.multipart("image", 'x"; evil=1', b"", "image/png")


def test_stable_name_is_content_derived():
    assert logic.stable_name(b"abc", ".png") == logic.stable_name(b"abc", ".png")
    assert logic.stable_name(b"abc", ".png") != logic.stable_name(b"abd", ".png")


def test_output_files_filters_by_suffix():
    entry = {
        "outputs": {
            "10": {
                "images": [
                    {"filename": "a.png", "subfolder": "", "type": "output"},
                    {"filename": "../x.png"},
                    {"filename": "b.mp4"},
                ]
            },
            "11": {"gifs": "bad"},
        }
    }
    assert [f["filename"] for f in logic.output_files(entry, (".png",))] == ["a.png"]
    assert logic.output_files(None, (".png",)) == []


def test_tripo_bodies():
    assert b'"prompt": "a chair"' in logic.tripo_create("text3d", prompt="a chair")
    assert b'"input": "tok"' in logic.tripo_create("image3d", token="tok")
    with pytest.raises(logic.GenerationError):
        logic.tripo_create("video")


def _io(kinds):
    return {str(i): {"class_type": k, "inputs": {}} for i, k in enumerate(kinds, 1)}


def test_check_mode_accepts_exact_io():
    graph = logic.validate_workflow(logic.image_to_glb("hy", "src.png", 1, 20, 192))
    assert logic.check_mode(graph, "glb") == {"LoadImage": "2", "SaveGLB": "10"}
    graph = logic.validate_workflow(logic.inpaint("m", "a.png", "b.png", "x", "", 0.5, 1, 20))
    assert logic.check_mode(graph, "inpaint")["LoadImageMask"] == "6"


def test_check_mode_names_offending_nodes():
    graph = logic.validate_workflow(logic.text_to_image("m", "a", "", 512, 512, 1, 20))
    graph["11"] = {"class_type": "SaveVideo", "inputs": {}}
    with pytest.raises(logic.GenerationError, match="11\\(SaveVideo\\)"):
        logic.check_mode(graph, "image")


def test_check_mode_reports_missing_output():
    graph = logic.validate_workflow(logic.text_to_image("m", "a", "", 512, 512, 1, 20))
    del graph["10"]
    with pytest.raises(logic.GenerationError, match="SaveImage"):
        logic.check_mode(graph, "image")


def test_unknown_node_names_are_listed():
    graph = {
        "1": {"class_type": "PythonScript", "inputs": {}},
        "2": {"class_type": "SaveImage", "inputs": {}},
    }
    with pytest.raises(logic.GenerationError, match="1\\(PythonScript\\)"):
        logic.validate_workflow(graph)


def test_create_body_must_match_token():
    body = logic.tripo_create("image3d", token="tok-1")
    logic.check_create_body(body, "tok-1")
    with pytest.raises(logic.GenerationError):
        logic.check_create_body(body, "other")
    extra = b'{"model": "%s", "input": "tok-1", "style": "x"}' % logic.TRIPO_MODEL.encode()
    with pytest.raises(logic.GenerationError):
        logic.check_create_body(extra, "tok-1")


@pytest.mark.parametrize("name", ["UNETLoader", "WanFirstLastFrameToVideo", "ModelSamplingSD3"])
def test_new_wan_nodes_are_allowed_but_unknown_ones_are_not(name):
    assert name in logic.ALLOWED_NODES
    graph = {"1": {"class_type": "EvilNode", "inputs": {}}}
    with pytest.raises(logic.GenerationError):
        logic.validate_workflow(graph)


def test_first_last_video_passes_validation_and_mode():
    graph = logic.first_last_video(
        "wan.safetensors",
        "t5.safetensors",
        "vae.safetensors",
        "clip_h.safetensors",
        "start.png",
        "end.png",
        "a cube turns",
        "",
        512,
        512,
        33,
        16,
        1,
        20,
    )
    assert logic.validate_workflow(graph) == graph
    assert {n["class_type"] for n in graph.values()} <= logic.ALLOWED_NODES
    ids = logic.check_mode(graph, "first_last")
    assert ids["SaveVideo"] == "16"
    assert sorted(n["inputs"]["image"] for n in graph.values() if n["class_type"] == "LoadImage") == [
        "end.png",
        "start.png",
    ]


@pytest.mark.parametrize("frames", [4, 30])
def test_first_last_video_frame_count_must_be_4n_plus_1(frames):
    with pytest.raises(logic.GenerationError):
        logic.first_last_video("u", "t", "v", "c", "a.png", "b.png", "x", "", 512, 512, frames, 16, 1, 20)


def test_panorama_is_2_to_1_still_and_checked():
    graph = logic.panorama("m.safetensors", "sky", "", 2048, 1024, 1, 20)
    assert logic.check_mode(graph, "panorama") == {"SaveImage": "10"}
    assert graph["10"]["inputs"]["filename_prefix"] == "MRelay/sky"
    with pytest.raises(logic.GenerationError):
        logic.panorama("m.safetensors", "sky", "", 1024, 1024, 1, 20)
    bad = logic.text_to_image("m", "sky", "", 1024, 512, 1, 20)
    bad["5"]["inputs"]["width"] = 1000
    with pytest.raises(logic.GenerationError, match="两倍"):
        logic.check_mode(bad, "panorama")


def test_tripo_multiview_body_pads_to_four_slots():
    body = json.loads(logic.tripo_multiview(["t1", "t2"]))
    assert body["inputs"] == [{"file_token": "t1"}, {"file_token": "t2"}, "", ""]
    with pytest.raises(logic.GenerationError):
        logic.tripo_multiview(["t"])
    with pytest.raises(logic.GenerationError):
        logic.tripo_multiview(["a", "b", "c", "d", "e"])

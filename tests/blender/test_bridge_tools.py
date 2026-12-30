"""The shipped Rust server driving the shipped bridge inside this process: what an agent's `check` and
`look` answer."""

import base64
import json
import os
import queue
import subprocess
import threading
import time

import bpy
import numpy as np
import pytest

pytestmark = pytest.mark.timeout(300)


class Agent:
    """An MCP client of rust-blender-mcp. The bridge only works while this thread ticks it."""

    def __init__(self, server, bridge):
        self.bridge, self.sent, self.replies = bridge, 0, queue.Queue()
        self.server = subprocess.Popen(
            [str(server), "--pid", str(os.getpid())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        threading.Thread(target=self._read, daemon=True).start()
        client = {"name": "test", "version": "0"}
        self.request(
            "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": client}
        )
        self.send({"method": "notifications/initialized"})

    def _read(self):
        for line in self.server.stdout:
            self.replies.put(json.loads(line))

    def send(self, message):
        self.server.stdin.write((json.dumps({"jsonrpc": "2.0", **message}) + "\n").encode())
        self.server.stdin.flush()

    def request(self, method, params):
        self.sent += 1
        self.send({"id": self.sent, "method": method, "params": params})
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            self.bridge.tick()
            try:
                reply = self.replies.get(timeout=0.01)
            except queue.Empty:
                continue
            if reply.get("id") == self.sent:
                return reply["result"]
        raise TimeoutError(method)

    def call(self, tool, **arguments):
        """(text, images) of one tool call that has to succeed."""
        result = self.request("tools/call", {"name": tool, "arguments": arguments})
        text = "\n".join(c["text"] for c in result["content"] if c["type"] == "text")
        assert not result.get("isError"), text
        return text, [base64.b64decode(c["data"]) for c in result["content"] if c["type"] == "image"]

    def close(self):
        self.server.stdin.close()
        self.server.wait(timeout=10)


@pytest.fixture(scope="module")
def agent(enabled):
    from mrelay.agent import rust_host

    if not rust_host.available():
        pytest.skip("no Rust build for this platform")
    server, _ = rust_host.components()
    client = Agent(server, rust_host.start(headless=True, launched=True))
    yield client
    client.close()
    rust_host.stop()


@pytest.fixture(autouse=True)
def factory_scene():
    bpy.ops.wm.read_homefile(use_factory_startup=True)


def pixels(agent, tmp_path, **arguments):
    _, images = agent.call("look", size=256, **arguments)
    path = tmp_path / "look.jpg"
    path.write_bytes(images[0])
    image = bpy.data.images.load(str(path))
    width, height = image.size
    out = np.empty(width * height * 4, dtype=np.float32)
    image.pixels.foreach_get(out)
    bpy.data.images.remove(image)
    return out.reshape(height, width, 4)[..., :3]


def add_mesh(name, verts, faces, scale=(1, 1, 1), x=0.0):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    obj.scale, obj.location.x = scale, x
    bpy.context.scene.collection.objects.link(obj)


def test_check_judges_a_mirrored_mesh_by_its_own_normals(agent):
    cube = bpy.context.scene.objects["Cube"]
    cube.name, cube.scale.x = "Mirrored", -1
    verts = [v.co.copy() for v in cube.data.vertices]
    inward = [list(p.vertices)[::-1] for p in cube.data.polygons]
    add_mesh("InwardMirrored", verts, inward, scale=(-1, 1, 1), x=4)
    add_mesh("NoFaces", verts, [], x=8)
    bpy.context.view_layer.update()

    text, _ = agent.call("measure", action="check", objects=["Mirrored", "InwardMirrored", "NoFaces"])
    report = dict.fromkeys(["Mirrored", "InwardMirrored", "NoFaces"], "")
    for line in text.splitlines():
        if not line.startswith(" "):
            name = line.partition(":")[0]
        if name in report:
            report[name] += line + "\n"
    assert "ERROR" not in report["Mirrored"] and "negative scale" in report["Mirrored"], text
    assert "ERROR inside-out" in report["InwardMirrored"], text
    assert "ERROR no faces" in report["NoFaces"], text


@pytest.mark.parametrize("crop_to_border", [False, True])
def test_look_ignores_the_render_border_the_scene_has_on(agent, tmp_path, crop_to_border):
    render = bpy.context.scene.render
    whole = {view: pixels(agent, tmp_path, view=view) for view in ("camera", "angles")}
    render.use_border, render.use_crop_to_border = True, crop_to_border
    render.border_max_x = render.border_max_y = 0.1
    for view, expected in whole.items():
        got = pixels(agent, tmp_path, view=view)
        assert got.shape == expected.shape and np.abs(got - expected).mean() < 0.01, view
    assert render.use_border and render.use_crop_to_border == crop_to_border
    assert render.border_max_x == pytest.approx(0.1)


@pytest.mark.parametrize("view", ["camera", "angles"])
def test_look_shows_a_hidden_object_asked_for_by_name(agent, tmp_path, view):
    cube = bpy.context.scene.objects["Cube"]
    expected = pixels(agent, tmp_path, view=view, targets=["Cube"])
    cube.hide_render = True
    got = pixels(agent, tmp_path, view=view, targets=["Cube"])
    assert got.shape == expected.shape and np.abs(got - expected).mean() < 0.01
    assert cube.hide_render

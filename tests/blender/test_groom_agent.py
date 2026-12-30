"""The way an agent works on hair that is already there, over the real MCP server.

It recognises the hair, lines the drawing up, looks, draws where a lock should go, looks again and clears what
crosses.
Every picture has to reach the agent as a picture."""

import base64
import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_author  # noqa: E402
import test_groom_views  # noqa: E402
import test_mcp_host  # noqa: E402
from test_groom_author import hair_of, ok, points  # noqa: E402
from test_groom_views import lines_of, sheet_of, told  # noqa: E402

from mrelay.agent import mcp_ops  # noqa: E402

empty, head, folder = test_groom_author.empty, test_groom_author.head, test_groom_views.folder


@pytest.fixture
def agent(enabled):
    mcp_ops.shutdown()
    enabled.mcp_enabled, enabled.mcp_port = True, 0
    enabled.permission_tier = "自动执行"
    assert test_mcp_host.human("mcp.start").ok

    def use(name, **arguments):
        status, body = test_mcp_host.drive_call(name, arguments)
        assert status == 200, body
        content = body["result"]["content"]
        text = next(c["text"] for c in content if c["type"] == "text")
        assert not body["result"]["isError"], (name, text)
        pictures = [base64.b64decode(c["data"]) for c in content if c["type"] == "image"]
        return json.loads(text), pictures

    yield use
    mcp_ops.shutdown()
    enabled.mcp_enabled, enabled.permission_tier = False, "需确认"


def test_old_hair_is_brought_onto_a_drawing(head, folder, agent):
    from mrelay.character.groom import author

    scene = bpy.context.scene
    scene.mrelay_groom.head = head
    ok("groom.load_preset", name="短发")
    path, columns, rows = sheet_of(folder)
    ok("groom.views", path=path, views=json.dumps(columns), rows=json.dumps(rows))
    lines, _ = lines_of("罩子")
    lock = "罩子·4"
    # now the hair is somewhere else, and nobody knows how it was made
    ok(
        "groom.set_params",
        group="罩子",
        lock=lock,
        values=json.dumps({"hair.hook_side": 60, "hair.length": 0.8}),
    )
    del scene[author.KEY], scene[author.VIEWS]
    bpy.ops.object.select_all(action="DESELECT")
    for o in scene.objects:
        o.select_set(o.name.startswith("Hair."))
    away = points(hair_of("罩子"))

    agent("groom.adopt")
    _, pictures = agent("groom.views", path=path, views=json.dumps(columns), rows=json.dumps(rows))
    assert pictures and pictures[0].startswith(b"\x89PNG")
    said, pictures = agent("groom.look", names=True, size=360)
    assert pictures and lock in json.dumps(said, ensure_ascii=False)
    seen = {k: json.loads(told(lines[lock], k))[k] for k in ("right", "front")}
    said, pictures = agent("groom.trace", lines=json.dumps({lock: seen}))
    assert pictures and lock in json.dumps(said, ensure_ascii=False)
    now, _ = lines_of("罩子")
    for view in seen:
        want, have = np.array(lines[lock][view])[:, :2], np.array(now[lock][view])[:, :2]
        assert np.linalg.norm(want[-1] - have[-1]) < 20, view  # a twentieth of the height of the head
    moved = np.linalg.norm(points(hair_of("罩子")) - away, axis=1)
    assert moved.max() > 0.05 * np.ptp(away[:, 2]) and np.median(moved) < 0.01 * np.ptp(away[:, 2])
    said, _ = agent("groom.solve")
    assert not [p for p in said.get("problems", []) if p["kind"] in ("发束互穿", "穿身体")]
    agent("groom.trace", lock=lock, forget=True, look=False)


def test_what_an_agent_gets_wrong_is_told_to_it(head, folder, agent):
    bpy.context.scene.mrelay_groom.head = head
    ok("groom.load_preset", name="短发")
    _, body = test_mcp_host.drive_call("groom.set_params", {"group": "罩子", "values": '{"hair.hok": 3}'})
    assert body["result"]["isError"] and "hair.hok" in body["result"]["content"][0]["text"]
    _, body = test_mcp_host.drive_call(
        "groom.trace", {"lines": '{"罩子·99": {"front": [[1, 2], [3, 4], [5, 6]]}}'}
    )
    assert body["result"]["isError"]

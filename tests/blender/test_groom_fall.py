"""Long hair is one body at the root and only comes apart on its way down."""

import itertools
import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_author  # noqa: E402
import test_groom_views  # noqa: E402
from test_groom_author import call, ok  # noqa: E402
from test_groom_views import calibrated  # noqa: E402

empty, head, folder = test_groom_author.empty, test_groom_author.head, test_groom_views.folder

GROUPS = {
    "左": {"line": [[1940, 400], [1935, 520], [1890, 640], [1900, 760]]},
    "中": {"line": [[2000, 400], [2000, 520], [2010, 640], [1990, 760]], "level": 1},
    "右": {"line": [[2060, 400], [2065, 520], [2110, 640], [2100, 760]]},
}
EDGES = {"right": {"back": [[1300, 400], [1320, 760]], "front": [[1200, 400], [1230, 760]]}}


def fall(**more):
    asked = {"groups": json.dumps(GROUPS), "edges": json.dumps(EDGES), "split": 540, "look": False, **more}
    return call("groom.fall", **asked)


@pytest.fixture
def net(head, folder):
    from mrelay.character.groom import block

    calibrated(folder)
    said = fall()
    assert said.ok, said.message
    obj = bpy.data.objects["Hair.垂发"]
    where = block._start(bpy.context)[1]
    return block._read(obj, where)


def test_the_roots_leave_no_room_and_the_ends_come_apart(net):
    from mrelay.character.groom import block

    seen = block._start(bpy.context)[2]
    across = {
        n: seen["back"].pixels(net.points[q])[..., 0] for n, q in zip(net.names, net.lines, strict=True)
    }
    row = 6  # past the part that is tucked in, above the split
    spans = [(across[n][:, row].min(), across[n][:, row].max()) for n in GROUPS]
    spans.sort()
    assert all(a[1] >= b[0] for a, b in itertools.pairwise(spans)), spans
    ends = sorted((across[n][:, -1].min(), across[n][:, -1].max()) for n in GROUPS)
    assert all(a[1] < b[0] for a, b in itertools.pairwise(ends)), ends


def test_a_group_is_widest_low_down_and_its_strands_start_inside_it(net):
    lines = dict(zip(net.names, net.lines, strict=True))
    for n in GROUPS:
        g = net.points[lines[n]]
        wide = np.linalg.norm(g[-1] - g[0], axis=1)
        assert (
            wide[0] > 0.3 * wide.max() and wide[-1] < 0.15 * wide.max()
        )  # neither a point at the root nor a board
        for k in (1, 2):
            root = net.points[lines[f"{n}.{k}"]][:, 0].mean(0)
            near = np.linalg.norm(g.mean(0) - root, axis=1)
            assert near.min() < 0.6 * wide.max()


def test_bad_asks_are_told(head, folder):
    calibrated(folder)
    assert "至少两组" in fall(groups=json.dumps({"中": GROUPS["中"]})).message
    assert "edges" in fall(edges="{}").message
    assert "strands" in fall(groups=json.dumps({**GROUPS, "中": {**GROUPS["中"], "strands": 9}})).message
    assert ok("groom.fall", groups=json.dumps(GROUPS), edges=json.dumps(EDGES), split=540, look=False)
    assert fall().ok  # the same name is laid again in place

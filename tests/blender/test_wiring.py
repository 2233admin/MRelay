"""`geometry.wiring` on real objects."""

import json

import pytest

bpy = pytest.importorskip("bpy")

import test_groom_author  # noqa: E402
from test_groom_author import call, ok  # noqa: E402

empty = test_groom_author.empty


def tube(name, x=0.0, long=6, wide=1):
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=wide, depth=long, location=(x, 0, 0))
    bpy.context.object.name = name
    return name


def test_tubes_apart_are_fine_and_tubes_stuck_through_each_other_are_not(empty):
    a, b, c = tube("a"), tube("b, in", 0.1, 4, 0.8), tube("c", 9)
    apart = ok("geometry.wiring", objects=f"{a},{c}").outputs
    assert (apart["pieces"], apart["buried"], apart["crossings"], apart["faults"]) == (2, 0, 0, [])
    within = ok("geometry.wiring", objects=json.dumps([a, b])).outputs
    assert within["buried"] > 0.2 and "焊成一张网" in within["faults"][0]
    assert ok("geometry.wiring", objects=f"{a},{tube('d', 0.4)}").outputs["crossings"] == 1


def test_rings_and_the_budget(empty):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=12, radius=1)
    name = bpy.context.object.name
    at = json.dumps({"顶": [0, 0, 0.9], "旁": [1, 0, 0]})
    told = ok("geometry.wiring", objects=name, at=at, across=1.2, most=50).outputs
    assert told["rings"]["顶"] >= 2 and told["rings"]["旁"] == 0
    assert "50" in told["faults"][0] and "旁" in told["faults"][-1]


def test_a_wrong_name_is_told(empty):
    assert "没有" in str(call("geometry.wiring", objects="nobody").message)

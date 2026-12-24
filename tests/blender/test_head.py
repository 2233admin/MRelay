import json
from collections import Counter

import bpy
import numpy as np
import pytest


@pytest.fixture
def built():
    from mrelay.character import head, ops

    numbers = json.loads((ops.ASSETS / "heads" / "anime.json").read_text(encoding="utf-8"))
    return numbers, *head.build(numbers)


def test_a_new_head_is_all_quads_open_only_at_neck_eye_and_middle(built):
    _, p, faces, marks = built
    assert all(len(set(f)) == 4 for f in faces.tolist())
    edges = Counter(tuple(sorted((f[i], f[(i + 1) % 4]))) for f in faces.tolist() for i in range(4))
    assert max(edges.values()) == 2
    neck = set(marks["neck"])
    loose = [
        e for e, n in edges.items() if n == 1 and not set(e) <= neck and not all(p[k, 0] == 0 for k in e)
    ]
    assert len(loose) == len(marks["lid"])  # the back of the eye socket, behind the eyeball
    assert max(Counter(k for e in edges for k in e).values()) <= 6


def test_the_eyeball_sits_behind_the_lids(built):
    from mrelay.character import head

    numbers, p, _, marks = built
    ball = head._sphere(p[marks["lid"]] + [0, 0.035, 0], numbers["features"]["ball"])
    far = np.linalg.norm(p[marks["lid"]] - ball, axis=1)
    assert far.min() > numbers["features"]["ball"]


def test_tall_bodies_get_their_own_head(tmp_path, monkeypatch):
    from mrelay.blender import prefs
    from mrelay.core.ops import REGISTRY

    monkeypatch.setattr(prefs, "session_root", tmp_path)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    run = lambda op, **args: REGISTRY.invoke(op, args, bpy.context, actor="human", log_path=tmp_path / "log")  # noqa: E731
    run("character.base", height=1.6)
    for _ in range(2):
        result = run("character.proportion", preset="anime_adult_woman")
        assert result.ok, result.message
    assert bpy.data.objects["Doll.Head"].hide_render
    assert len([o for o in bpy.data.objects if o.name.startswith("Doll.New.Head")]) == 1
    head, body = bpy.data.objects["Doll.New.Head"], bpy.data.objects["Doll.Body"]
    top = max(v.co.z for v in head.data.vertices)
    assert top == pytest.approx(1.6, rel=0.02)
    assert min(v.co.z for v in head.data.vertices) < max(v.co.z for v in body.data.vertices)
    game = run("character.precision", level="game", budget=20000)
    assert game.outputs["fits"] and "Game.Doll.New.Head" in game.outputs["objects"]
    print(game.message)

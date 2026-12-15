"""Theme plans, parametric module geometry, thumbnail sizing and the autosave rules.

Geometry and rules are checked by properties over seeded random inputs.
"""

import random

import pytest

from mrelay.project import library, theme
from mrelay.project.autosave import (
    AutosaveSchedule,
    AutosaveSettings,
    SessionState,
    autosave_filename,
    autosave_location,
    modes_allow_autosave,
)


def _slot(**overrides):
    base = {"id": "wall", "name": "Wall", "kind": "model", "route": "parametric", "recipe": "box"}
    return {**base, **overrides}


def test_plan_accepts_valid_routes_and_dependencies():
    plan = theme.parse_plan(
        {
            "style": "industrial",
            "slots": [
                _slot(),
                _slot(id="arm", name="Arm", recipe="mechanical_arm", dependencies=["wall"]),
                {"id": "tex", "name": "Tex", "kind": "image", "route": "generate", "prompt": "paint"},
            ],
        }
    )
    assert [s["id"] for s in plan["slots"]] == ["wall", "arm", "tex"]
    assert theme.digest(plan) == theme.digest(plan)


@pytest.mark.parametrize(
    "bad",
    [
        {"id": "x", "name": "X", "route": "reuse"},  # reuse needs an asset id
        {"id": "x", "name": "X", "route": "generate"},  # generate needs a prompt
        {
            "id": "x",
            "name": "X",
            "kind": "image",
            "route": "parametric",
        },  # parametric is model or material only
        {"id": "x", "name": "X", "kind": "material", "route": "generate", "prompt": "p"},
        {"id": "x", "name": "X", "recipe": "castle", "route": "parametric"},
        {"id": "x", "name": "X", "size": [1, -1, 1], "route": "parametric"},
        {"id": "x", "name": "X", "unknown": 1, "route": "parametric"},
    ],
)
def test_plan_refuses_invalid_slots(bad):
    with pytest.raises(ValueError):
        theme.parse_plan({"style": "s", "slots": [bad]})


def test_plan_refuses_cycles_and_unknown_dependencies():
    with pytest.raises(ValueError):
        theme.parse_plan(
            {"style": "s", "slots": [_slot(id="a", dependencies=["b"]), _slot(id="b", dependencies=["a"])]}
        )
    with pytest.raises(ValueError):
        theme.parse_plan({"style": "s", "slots": [_slot(id="a", dependencies=["zz"])]})
    with pytest.raises(ValueError):
        theme.parse_plan({"style": "s", "slots": [_slot(id="a"), _slot(id="a")]})


def test_property_recipe_meshes_stand_on_ground_with_valid_faces():
    rng = random.Random(11)
    for recipe in theme.RECIPES:
        for _ in range(40):
            size = (rng.uniform(0.2, 6.0), rng.uniform(0.2, 6.0), rng.uniform(0.2, 6.0))
            verts, faces = theme.recipe_mesh(recipe, size)
            assert verts and faces
            assert all(0 <= i < len(verts) for face in faces for i in face)
            zs = [v[2] for v in verts]
            assert min(zs) == pytest.approx(0.0, abs=1e-9)
            assert max(zs) == pytest.approx(size[2], rel=1e-9, abs=1e-9)
            xs = [v[0] for v in verts]
            ys = [v[1] for v in verts]
            # Fence posts and workbench legs have fixed sections (0.06 m, 0.07 m) that overhang small sizes.
            slack = {"fence": 0.06, "workbench": 0.07}.get(recipe, 1e-9)
            assert max(xs) - min(xs) <= size[0] + slack
            assert max(ys) - min(ys) <= size[1] + slack


def test_property_cylinder_bounds_match_size():
    rng = random.Random(5)
    for _ in range(30):
        size = (rng.uniform(0.2, 5), rng.uniform(0.2, 5), rng.uniform(0.2, 5))
        verts, faces = theme.recipe_mesh("cylinder", size, segments=24)
        assert len(verts) == 48 and len(faces) == 26
        assert max(v[0] for v in verts) - min(v[0] for v in verts) == pytest.approx(size[0], rel=1e-9)
        assert max(v[1] for v in verts) - min(v[1] for v in verts) == pytest.approx(size[1], rel=1e-9)


def test_property_thumbnail_fit_keeps_aspect_and_bound():
    rng = random.Random(9)
    for _ in range(300):
        w, h = rng.randint(1, 9000), rng.randint(1, 9000)
        max_side = rng.randint(8, 1024)
        fw, fh = library.fit(w, h, max_side)
        assert 1 <= fw <= max(max_side, 1) and 1 <= fh <= max(max_side, 1)
        assert max(fw, fh) <= max(w, h)
        if max(w, h) > max_side:
            assert max(fw, fh) == max_side
    with pytest.raises(ValueError):
        library.fit(0, 3, 64)


def test_thumbnail_path_is_inside_project_cache():
    assert library.thumb_relpath("a" * 16) == "cache/thumbs/" + "a" * 16 + ".png"
    with pytest.raises(ValueError):
        library.thumb_relpath("../etc")


def test_autosave_waits_for_interval_then_writes_when_dirty_and_compatible():
    schedule = AutosaveSchedule(now=0.0)
    settings = AutosaveSettings(enabled=True, interval=120.0)
    ok = SessionState(
        studio_modal=True,
        other_modal=False,
        transaction=False,
        dirty=True,
        compatible=True,
        last_write_age=None,
    )
    assert schedule.poll(60.0, settings, lambda: ok) is False
    assert schedule.poll(121.0, settings, lambda: ok) is True


def test_autosave_defers_in_edit_mode_and_skips_clean_sessions():
    schedule = AutosaveSchedule(now=0.0)
    settings = AutosaveSettings(enabled=True, interval=10.0)
    busy = SessionState(True, False, False, dirty=True, compatible=False, last_write_age=None)
    assert schedule.poll(11.0, settings, lambda: busy) is False and schedule.scheduled is True
    clean = SessionState(True, False, False, dirty=False, compatible=True, last_write_age=None)
    fresh = AutosaveSchedule(now=0.0)
    assert fresh.poll(11.0, settings, lambda: clean) is False


def test_autosave_disabled_never_writes():
    schedule = AutosaveSchedule(now=0.0)
    state = SessionState(True, False, False, True, True, None)
    assert schedule.poll(1e6, AutosaveSettings(enabled=False, interval=1.0), lambda: state) is False


def test_modes_and_filenames():
    assert modes_allow_autosave({"EDIT"}, global_undo=True, image_steps=True) is False
    assert modes_allow_autosave({"OBJECT"}, global_undo=True, image_steps=True) is True
    assert modes_allow_autosave({"TEXTURE_PAINT"}, global_undo=True, image_steps=False) is False
    assert modes_allow_autosave({"TEXTURE_PAINT"}, global_undo=True, image_steps=True) is True
    assert autosave_filename("", 42) == "42_autosave.blend"
    assert autosave_filename("/x/y/shot.blend", 7) == "shot_7_autosave.blend"
    located = autosave_location("/proj", "/x/shot.blend", 7)
    assert located.endswith("/proj/.mrelay/autosave/shot_7_autosave.blend")

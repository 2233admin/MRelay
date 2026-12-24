"""Property checks for the scene-context rules. Pure Python: no bpy."""

import random
import string
from dataclasses import replace

import pytest

from mrelay.agent.scene_context import logic


def _snapshot(rng: random.Random, selected: int) -> logic.SceneSnapshot:
    names = tuple(
        "".join(rng.choice(string.ascii_letters + " _.") for _ in range(rng.randint(1, 90)))
        for _ in range(min(selected, logic.MAX_SELECTED_NAMES))
    )
    return logic.SceneSnapshot(
        blender_version="5.3.1",
        platform="Linux",
        file_path=rng.choice(["", "/tmp/a.blend"]),
        file_dirty=rng.random() < 0.5,
        scene_name="Scene",
        object_count=rng.randint(0, 5000),
        collection_count=rng.randint(0, 200),
        frame_current=rng.randint(-10, 300),
        frame_start=1,
        frame_end=250,
        fps=rng.choice([24.0, 23.976, 30.0, 60.0]),
        render_engine="BLENDER_EEVEE",
        unit_system="METRIC",
        mode="OBJECT",
        active_object=rng.choice(["", "Cube"]),
        active_type="MESH",
        selected_count=selected,
        selected=names,
    )


@pytest.mark.parametrize("seed", range(40))
def test_prompt_stays_within_budget(seed):
    rng = random.Random(seed)
    snap = _snapshot(rng, rng.randint(0, 3000))
    budget = rng.choice([200, 400, logic.DEFAULT_MAX_PROMPT_CHARS])
    text = logic.render_scene_prompt(snap, max_chars=budget)
    assert len(text) <= budget
    assert text.startswith(logic._HEADER[:20])


def test_prompt_lists_selection_then_counts_more():
    snap = _snapshot(random.Random(1), 0)
    snap = replace(snap, selected_count=9, selected=tuple(f"O{i}" for i in range(6)))
    line = logic._selection_line(snap)
    assert "+3 more" in line and "9 selected" in line


def test_fps_text_drops_trailing_zeros():
    assert logic.fps_text(24.0) == "24"
    assert logic.fps_text(23.976) == "23.976"


@pytest.mark.parametrize("total", [0, 1, 7, 100, 301])
@pytest.mark.parametrize("limit", [1, 5, 500])
def test_pages_cover_every_item_once(total, limit):
    items = list(range(total))
    seen, offset = [], 0
    while offset < total:
        chunk, offset = logic.page(items, offset, limit)
        assert chunk
        seen.extend(chunk)
    assert seen == items


def test_page_past_end_is_empty():
    assert logic.page([1, 2], 5, 3) == ([], 2)


def test_flatten_tree_is_depth_first_and_sorted():
    tree = {
        "name": "Scene Collection",
        "objects": ["Light", "Camera"],
        "children": [
            {"name": "B", "objects": ["b2", "b1"], "children": []},
            {"name": "A", "objects": ["a1"], "children": [{"name": "A1", "objects": ["x"], "children": []}]},
        ],
    }
    rows = logic.flatten_tree(tree)
    assert [r["object"] for r in rows] == ["Camera", "Light", "a1", "x", "b1", "b2"]
    assert [r["depth"] for r in rows] == [0, 0, 1, 2, 1, 1]


def test_match_objects_is_case_insensitive_substring_with_type_filter():
    rows = [("Cube", "MESH"), ("cube.001", "CURVE"), ("Sun", "LIGHT")]
    assert logic.match_objects(rows, "CUBE") == ["Cube", "cube.001"]
    assert logic.match_objects(rows, "cube", "MESH") == ["Cube"]
    assert logic.match_objects(rows, "") == ["Cube", "cube.001", "Sun"]


def test_modifier_summary_uses_key_fields_only():
    text = logic.modifier_summary("BEVEL", {"width": 0.02, "segments": 3, "harden_normals": True})
    assert text == "width=0.02, segments=3"
    assert logic.modifier_summary("UNKNOWN", {"x": 1}) == ""


def test_modifier_summary_names_linked_objects():
    text = logic.modifier_summary("BOOLEAN", {"operation": "DIFFERENCE", "object": {"name": "Cutter"}})
    assert text == "operation=DIFFERENCE, object=Cutter"


@pytest.mark.parametrize(
    ("start", "end", "ok"),
    [(1, 250, True), (5, 5, True), (10, 9, False), (0, logic.MAX_FRAME + 1, False)],
)
def test_frame_range_check(start, end, ok):
    assert (logic.check_frame_range(start, end) == "") is ok

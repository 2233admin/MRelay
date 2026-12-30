"""The hair panel: it draws in every state, and its sliders are the same numbers an agent reads and sets."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_author  # noqa: E402
from test_groom_author import hair_of, ok, points  # noqa: E402
from test_ui import Layout as Plain  # noqa: E402
from test_ui import new_log  # noqa: E402

empty, head = test_groom_author.empty, test_groom_author.head


class Layout(Plain):
    def _child(self, *args, **kw):
        return Layout(self.log, self.open_panels)

    def prop_search(self, data, prop, others, name, **kw):
        assert prop in data.bl_rna.properties and name in others.bl_rna.properties


def draw(open_panels=True):
    from mrelay.ui import groom

    log = new_log()
    groom.MRELAY_PT_production_groom.draw(SimpleNamespace(layout=Layout(log, open_panels)), bpy.context)
    return {(name, getattr(values, "values", {}).get("group", "")) for name, _, values in log["ops"]}, log


def pick(group):
    state = bpy.context.scene.mrelay_groom
    state.group = [g.name for g in state.groups].index(group)
    bpy.context.scene.mrelay_hair.lock = ""


def test_it_starts_from_hair_or_from_a_style():
    buttons, _ = draw()
    assert {n for n, _ in buttons} >= {"mrelay.groom_adopt", "mrelay.groom_load_preset"}


@pytest.mark.parametrize("open_panels", (True, False))
def test_it_draws_every_group(head, open_panels):
    from mrelay.character.groom import author

    bpy.context.scene.mrelay_groom.head = head
    ok("groom.load_preset", name="短发")
    for g in author.read(bpy.context.scene)["groups"]:
        pick(g["name"])
        buttons, _ = draw(open_panels)
        assert (("mrelay.groom_delete", g["name"]) in buttons) == open_panels


def test_a_slider_and_an_agent_mean_the_same_number(head):
    scene = bpy.context.scene
    scene.mrelay_groom.head = head
    ok("groom.load_preset", name="长直")
    pick("罩子")
    before = points(hair_of("罩子"))
    scene.mrelay_hair.guide_height = 1.3
    now = ok("groom.params", group="罩子").outputs["params"]
    assert next(p["value"] for p in now if p["path"] == "guide.height") == pytest.approx(1.3)
    assert np.ptp(points(hair_of("罩子"))[:, 2]) < 0.85 * np.ptp(before[:, 2])
    ok("groom.set_params", group="罩子", values=json.dumps({"fill.count": 9}))
    assert scene.mrelay_hair.fill_count == 9


def test_a_slider_can_be_meant_for_one_lock_only(head):
    scene = bpy.context.scene
    scene.mrelay_groom.head = head
    ok("groom.load_preset", name="长直")
    pick("罩子")
    whole = scene.mrelay_hair.hair_hook
    scene.mrelay_hair.lock = "罩子·4"
    scene.mrelay_hair.hair_hook = 40
    scene.mrelay_hair.lock = "罩子·5"
    assert scene.mrelay_hair.hair_hook != 40
    scene.mrelay_hair.lock = ""
    assert scene.mrelay_hair.hair_hook == whole
    scene.mrelay_hair.lock = "罩子·4·尖2"  # a point of an end stands for its lock
    assert scene.mrelay_hair.hair_hook == 40


def test_hair_that_was_only_recognised_and_a_traced_step_are_drawn(head):
    from mrelay.character.groom import author, props

    scene = bpy.context.scene
    scene.mrelay_groom.head = head
    ok("groom.load_preset", name="短发")
    del scene[author.KEY]
    with props.quiet():
        step = scene.mrelay_groom.steps.add()
        step.tool, step.traced = "TRACE", json.dumps({"罩子·1": {"seen": {}, "hold": -1}})
        scene.mrelay_groom.index = 0
    pick("罩子")
    buttons, log = draw()
    assert not {b for b in buttons if b[0] == "mrelay.groom_duplicate"}
    assert "罩子·1" in log["labels"] and "mrelay.groom_trace" in {n for n, _ in buttons}


def test_every_button_of_the_panel_is_declared():
    """The catalogue does not know these buttons: one that nobody declares is silently not drawn."""
    import inspect
    import re

    from mrelay.ui import groom

    drawn = set(re.findall(r'act\(\w+, "(groom\.\w+)"', inspect.getsource(groom)))
    assert drawn == groom.OWN


def test_a_sentence_can_be_written_and_ticked_off(head):
    bpy.context.scene.mrelay_groom.head = head
    ok("groom.load_preset", name="短发")
    ok("groom.tell", text="发尖再细点")
    _, log = draw(True)
    told = [v.values for n, _, v in log["ops"] if n == "mrelay.groom_tell"]
    assert [sorted(v) for v in told] == [["text"], ["done"]]
    assert any("发尖再细点" in t for t in log["labels"])

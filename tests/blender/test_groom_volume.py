"""Locks with a body are told from a few wide panels, and nothing small is put on panels."""

import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_block  # noqa: E402
from test_groom_author import call, ok  # noqa: E402
from test_groom_plan import _one, _plan  # noqa: E402

empty, head, cap = test_groom_block.empty, test_groom_block.head, test_groom_block.cap
folder = test_groom_block.folder

FACE = np.array([-0.8, -1.0, -1.0]), np.array([0.8, -0.2, 0.6])


def _round_head(many, laid):
    """A ball of hair in `many` parts from top to bottom: laid on one another, or one sheet with grooves."""
    from mrelay.character.groom.guide import tree_of

    side, high = np.linspace(0, 2 * np.pi, 721), np.linspace(-1.2, 1.2, 40)
    x = side * many / (2 * np.pi) % 1
    far = 1.2 + 0.1 * (x if laid else 4 * x * (1 - x))
    points = [[f * np.sin(a), -f * np.cos(a), z] for z in high for a, f in zip(side, far, strict=True)]
    corners = [r * 721 + c for r in range(39) for c in range(720)]
    faces = [(k, k + 1, k + 722, k + 721) for k in corners]
    return tree_of(points, faces), np.array(points)


@pytest.mark.parametrize(("many", "laid", "good"), [(40, True, True), (40, False, False), (8, True, False)])
def test_grooves_in_a_sheet_are_not_locks_and_few_wide_ones_are_not_enough(many, laid, good):
    from mrelay.character.groom import volume

    found = volume.measure(*_round_head(many, laid), FACE)
    assert volume.told(found, [])[0] is good, found


def _open(**more):
    return call(
        "groom.open",
        locks=json.dumps({"碎": {"from": "刘海中", "front": [[1, 1, 1], [1, 9, 1]]}}),
        look=False,
        **more,
    )


def test_detail_waits_for_the_shape_and_a_waiver_is_told(cap):
    from mrelay.character.groom import plan, volume

    for key in (plan.KEY, volume.ANYWAY):  # the scene of the test before
        bpy.context.scene.pop(key, None)
    assert "先别" not in _open().message  # without a plan it is somebody at the sliders
    names = test_groom_block.net().names
    assert _plan({n: _one("定势" if n == names[0] else "过渡") for n in names}).ok
    said = _open()
    assert not said.ok and "先别做碎发" in said.message
    assert ok("groom.finish", denser=2, look=False).ok  # a round section needs these columns
    assert "先别再加密" in call("groom.finish", denser=1, look=False).message
    assert ok("groom.finish", denser=1, look=False, anyway="画里就是一大片").ok
    told = ok("groom.steps")
    assert "画里就是一大片" in told.message
    assert [s for s in told.outputs["steps"] if s["n"] == 10 and not s["ok"]]


def test_only_the_first_failure_is_told_and_no_progress_is_noticed(tmp_path):
    from mrelay.character.groom import volume

    def rows(n, bad):
        return [{"n": 0, "ok": True, "bad": 0}, {"n": n, "ok": False, "bad": bad}]

    assert [volume.stuck(tmp_path, rows(4, b)) for b in (10, 10, 9)] == [0, 0, 3]
    assert volume.stuck(tmp_path, rows(4, 3)) == 0  # better
    assert volume.stuck(tmp_path, rows(5, 3)) == 0  # another step

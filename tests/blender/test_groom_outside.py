"""Tools of others: pinned, checked, fetched when they are missing, run without a window."""

import hashlib
import json

import numpy as np
import pytest

bpy = pytest.importorskip("bpy")

import test_groom_author  # noqa: E402
import test_groom_views  # noqa: E402
from test_groom_author import call, ok  # noqa: E402
from test_groom_views import calibrated  # noqa: E402
from test_vision_kit import use  # noqa: E402

COLOURS = json.dumps({"hair": [[400, 225]], "skin": [[400, 520]]})
empty, head, folder = test_groom_author.empty, test_groom_author.head, test_groom_views.folder

# What stands in for the depth model: nearer where it is redder. It leaves word that it was asked.
WORKER = """
import sys, numpy as np
from pathlib import Path
model, given, made = sys.argv[1:4]
sys.stderr = sys.stdout
note = Path(model).with_name("asked")
note.write_text(str(int(note.read_text()) + 1 if note.exists() else 1))
if Path(model).read_bytes() == b"broken":
    raise RuntimeError("no such net")
with np.load(given) as pictures:
    np.savez(made, **{k: pictures[k][..., 0] - pictures[k][..., 2] for k in pictures.files})
"""


@pytest.fixture
def tools(tmp_path, monkeypatch):
    """No tool fetched yet, and a folder of their own for them."""
    from mrelay.vision import kit

    monkeypatch.setattr(kit, "root", lambda: tmp_path / "tools")
    kit._NOW.clear()


def test_the_second_opinion_sees_drawing_and_model_from_one_place(head, folder):
    pytest.importorskip("scipy")
    from mrelay.blender import prefs
    from mrelay.character.groom import outside

    calibrated(folder)
    ok("groom.cap", look=False)
    calibrated(folder, colours=COLOURS)  # with hair on it
    out = ok("groom.second").outputs["views"]
    assert set(out) == {"front", "left", "right"} and any("IoU" in s for s in out["front"]["said"])
    place = prefs.log_dir() / "groom" / "second"
    assert all(q["picture"] == str(place / f"{n}.png") for n, q in out.items())
    assert all((place / f"{n}.png").is_file() for n in out)
    assert [p.name for p in place.parent.iterdir() if p.name.startswith("second")] == ["second"]
    a, b = (np.asarray(load(place / k / "head_front.png")) for k in ("views", "renders"))
    assert a.shape == b.shape == (outside.PIXELS, outside.PIXELS, 3) and a.std() > 0 and b.std() > 0


def test_what_was_taken_over_is_what_its_author_wrote():
    from mrelay.character.groom import outside

    home = outside.CHECK.parent
    assert "AFFERO" in (home / "LICENSE").read_text("utf-8")
    assert "AGPL-3.0" in (home / "README.md").read_text("utf-8")

    def sum_(p):
        return hashlib.sha256(p.read_bytes().replace(b"\r", b"")).hexdigest()[:16]

    sums = sorted(f"{sum_(p)} {p.relative_to(home).as_posix()}" for p in home.rglob("*.py"))
    assert hashlib.sha256("\n".join(sums).encode()).hexdigest()[:16] == "2a1c3a127f28c281", (
        "改了青龙的文件：放回原样，要改就在外面包一层"
    )


def test_depth_is_told_by_the_same_eye_for_both(tools, head, folder, tmp_path, monkeypatch):
    from mrelay.vision import eye, kit

    calibrated(folder)
    ok("groom.cap", look=False)
    calibrated(folder, colours=COLOURS)
    result = call("groom.depth")
    assert not result.ok and "vision.fetch" in result.message
    own = tmp_path / "own"
    own.mkdir()
    (own / "model.onnx").write_bytes(b"net")
    assert use(name="深度", folder=str(own)).ok
    (own / "worker.py").write_text(WORKER, "utf-8")
    monkeypatch.setattr(eye, "WORKER", own / "worker.py")
    monkeypatch.setattr(kit, "runner", kit.python)
    result = ok("groom.depth")
    assert (folder / result.outputs["picture"]).is_file() and result.outputs["locks"]
    assert {"lock", "view", "nearer", "give_or_take"} == set(result.outputs["locks"][0])
    ok("groom.depth")
    assert (own / "asked").read_text() == "1"  # it has seen all of this before
    (own / "model.onnx").write_bytes(b"broken")
    ok("groom.cut", cuts=json.dumps({"后中右|后中左": 0.4}), look=False)
    result = call("groom.depth")
    assert not result.ok and "no such net" in result.message
    bpy.context.scene.mrelay_groom.held = '["front"]'
    result = call("groom.depth", views="front")
    assert (
        not result.ok and "留出来" in result.message
    )  # a view that is held back is not told about here either


def test_the_difference_is_told_in_heads_whatever_the_scale_of_the_eye():
    from mrelay.character.groom import depth

    true = np.random.default_rng(1).uniform(0, 1, (60, 60))
    both = np.ones_like(true, bool)
    moved = true.copy()
    moved[:12, :12] += 0.1
    near, wrong = depth.nearer(-3 + 0.5 * moved, 7 + 4 * true, true, both)
    assert abs(np.median(near[:12, :12]) - 0.1) < 0.01 and abs(np.median(near[12:])) < 0.01
    assert np.abs(wrong).max() < 1e-6


def load(path):
    from PIL import Image

    return Image.open(path).convert("RGB")

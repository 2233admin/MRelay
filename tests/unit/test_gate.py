# SPDX-License-Identifier: GPL-3.0-only
# Additional terms: see NOTICE
"""The gate every version goes through: what it reuses, what it compares, what it says."""

import importlib.util
from pathlib import Path

SPOT = Path(__file__).parents[2] / "tools" / "gate" / "gate.py"
spec = importlib.util.spec_from_file_location("gate", SPOT)
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def verdict(ok, *said):
    return {"ok": ok, "said": list(said), "run": "x", "saw": {}}


def test_a_check_is_kept_only_while_what_it_looks_at_stays_the_same():
    check = {"run": "x {model}", "on": ["发"]}
    before = {"ok": True, "said": [], "run": "x {model}", "saw": {"后发": "1"}}
    assert gate.reusable(check, {"后发": "1", "素体": "9"}, before)  # the body is not its business
    assert not gate.reusable(check, {"后发": "2"}, before)
    assert not gate.reusable(check, {"后发": "1", "侧发": "1"}, before)  # a new part counts as a change
    assert not gate.reusable(check, {"后发": "1"}, {**before, "ok": False})
    assert not gate.reusable({**check, "run": "y"}, {"后发": "1"}, before)
    assert not gate.reusable(check, {"后发": "1"}, None)


def test_a_check_that_grew_stricter_is_asked_again(tmp_path):
    (tmp_path / "ruler.py").write_text("LIMIT = 5\n", encoding="utf8")
    script = tmp_path / "look.py"
    script.write_text("import ruler\n", encoding="utf8")
    model = tmp_path / "a.blend"
    model.write_bytes(b"1")
    words = [str(script), str(model)]
    law = gate.rule(words, str(model))
    model.write_bytes(b"2")  # the parts have their own prints
    assert gate.rule(words, str(model)) == law
    (tmp_path / "ruler.py").write_text("LIMIT = 4\n", encoding="utf8")
    assert gate.rule(words, str(model)) != law
    check, saw = {"run": "x"}, {"后发": "1"}
    before = {"ok": True, "said": [], "run": "x", "saw": saw, "law": law}
    assert gate.reusable(check, saw, before, law)
    assert not gate.reusable(check, saw, before, gate.rule(words, str(model)))


def test_the_rig_checks_rest_on_our_own_files():
    found = {Path(p).name for p in gate.rests_on(str(SPOT.parents[1] / "rig" / "check.py"), set())}
    assert {"check.py", "home.py", "twist.py"} <= found


def test_a_version_that_went_wrong_goes_back_to_the_last_good_one(tmp_path):
    model, folder = tmp_path / "a.blend", tmp_path / "验收"
    folder.mkdir()
    plan = {"model": str(model), "folder": str(folder)}
    model.write_bytes(b"good")
    assert not gate.back(plan)  # nothing has passed yet
    gate.copy(plan["model"], gate.kept_in(plan))
    model.write_bytes(b"spoilt")
    assert gate.back(plan)
    assert model.read_bytes() == b"good"
    assert (folder / "退下来的.blend").read_bytes() == b"spoilt"


def test_a_check_without_parts_looks_at_everything():
    assert gate.watched({"run": "x"}, {"a": "1", "b": "2"}) == {"a": "1", "b": "2"}


def test_what_got_worse_and_what_got_better_is_told():
    history = [{"checks": {"手": verdict(False, "坏"), "脸": verdict(True)}}]
    worse, better, stuck = gate.compared({"手": verdict(True), "脸": verdict(False, "歪")}, history)
    assert (worse, better, stuck) == (["脸"], ["手"], {})


def test_the_same_fault_three_versions_running_is_a_matter_for_the_tool():
    history = [{"checks": {"腿": verdict(False, f"小腿只占 {n}%，太瘦")}} for n in (62, 69)]
    now = {"腿": verdict(False, "小腿只占 71%，太瘦", "膝盖太粗")}
    assert gate.compared(now, history)[2] == {"腿": ["小腿只占 #，太瘦"]}
    assert gate.compared(now, history[:1])[2] == {}
    fixed_between = [history[0], {"checks": {"腿": verdict(True)}}]
    assert gate.compared(now, fixed_between)[2] == {}


def test_a_command_speaks_with_its_exit_code(tmp_path):
    script = tmp_path / "check.py"
    script.write_text("import sys\nprint('杂音')\nprint('@ 坏了')\nsys.exit(1)\n", encoding="utf8")
    assert gate.run([str(script)]) == (False, ["坏了"])


def test_one_kind_of_fault_is_gathered_over_all_the_parts_that_have_it():
    parts = ["左袖", "右袖", "左袖口", "裙"]
    said = [
        "站着不动：皮肤从 左袖 里露出来 5 点，中心在 (0.12、-0.05、0.54)",
        "站着不动：皮肤从 左袖口 里露出来 8 点，中心在 (0.20、-0.05、0.44)",
        "站着不动：皮肤从 右袖 里露出来 4 点，中心在 (-0.12、-0.05、0.54)",
        "弯腰：裙 有 12% 的边被拉长",
    ]
    assert list(gate.spread(said, parts).values()) == [["左袖", "左袖口", "右袖"]]
    assert gate.halfway(said[:1], said, parts) == [["左袖"]]  # two mended, one forgotten
    assert gate.halfway([], said, parts) == [] and gate.halfway(said, said, parts) == []

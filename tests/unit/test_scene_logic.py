import pytest
from scene import logic


def test_origin_chain_and_cycle_rejected():
    origins = {"A": None, "B": None, "C": None}
    origins = logic.set_origin(origins, "B", "A")
    origins = logic.set_origin(origins, "C", "B")
    assert origins == {"A": None, "B": "A", "C": "B"}
    with pytest.raises(ValueError, match="成环"):
        logic.set_origin(origins, "A", "C")
    with pytest.raises(ValueError, match="成环"):
        logic.set_origin(origins, "A", "A")


def test_clearing_origin():
    assert logic.set_origin({"A": None, "B": "A"}, "B", None) == {"A": None, "B": None}


def test_grid_slots_center_and_wrap():
    slots = logic.grid_slots(3, 2)
    assert len(slots) == 3
    assert {x for x, _ in slots} == {-logic.SPACING / 2, logic.SPACING / 2}
    assert slots[0][1] == slots[1][1] > slots[2][1]


def test_grid_slots_requires_images():
    with pytest.raises(ValueError):
        logic.grid_slots(0, 3)


def test_sheet_ortho_scale_covers_wide_grid():
    wide = logic.sheet_ortho_scale(3, 3, (1920, 1080))
    tall = logic.sheet_ortho_scale(3, 3, (1080, 1920))
    assert wide == pytest.approx(logic.SPACING * 3)
    assert tall == pytest.approx(logic.SPACING * 3 * (1920 / 1080))


def test_plane_and_resolution_limits():
    x, y = logic.plane_half_size(32, 16)
    assert (x, y) == (pytest.approx(2.0), pytest.approx(1.0))
    assert logic.clamp_resolution(1, 100000) == (4, 65536)


def test_card_title_defaults_to_body_prefix():
    assert logic.card_title("  ", "x" * 30) == "x" * 20
    assert logic.card_title(" 茶杯 ", "body") == "茶杯"


def test_map_slot_fills_three_columns_downward():
    assert logic.map_slot(0) == (0, 0)
    assert logic.map_slot(2) == (620, 0)
    assert logic.map_slot(3) == (0, -300)


def test_flow_pairs_skip_roots_missing_and_self_origins():
    origins = {"a": None, "b": "a", "c": "b", "d": "gone", "e": "e"}
    assert logic.flow_pairs(origins) == [("a", "b"), ("b", "c")]

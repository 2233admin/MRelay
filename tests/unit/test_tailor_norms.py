# SPDX-License-Identifier: GPL-3.0-only
"""A pattern that no real garment would be cut like is said to be one, with the page it was read on."""

from mrelay.tailor import norms, pattern


def dress(inner=0.6, bow=0.13, ratio=1.8):
    return {
        "pieces": {
            "Belt": {"shape": {"kind": "strip", "long": 0.6, "high": 0.03}, "place": {}},
            "Skirt": {"shape": {"kind": "sector", "inner": inner, "high": 0.4, "sweep": 200}, "place": {}},
        },
        "seams": [["Skirt.waist", "Belt.bottom"]],
        "frills": {"Hem": {"on": ["Skirt.hem"], "ratio": ratio, "high": 0.05}},
        "bows": {"Bow": {"wide": 0.3, "high": bow, "z": 1.0, "on": "Belt"}},
        "refs": {"Skirt": norms.MAID},
    }


def odd(data):
    return {(o["piece"], o["what"]) for o in norms.compare(pattern.Pattern(data))}


def test_a_pattern_cut_like_a_real_dress_has_nothing_to_say():
    assert odd(dress()) == set()


def test_what_no_one_sews_is_named():
    assert odd(dress(bow=0.06)) == {("Bow", norms.TABLE["bow high/wide"][2])}
    assert odd(dress(ratio=1.2)) == {("Hem", norms.TABLE["ruffle"][2])}
    assert ("Skirt", norms.TABLE["flared waist"][2]) in odd(dress(inner=1.2))


def test_every_number_names_its_page_and_parts_without_one_are_listed():
    assert all(row["pages"] and row["pages"][0].startswith("https://") for row in norms.table())
    assert norms.unread(pattern.Pattern(dress())) == ["Belt"]

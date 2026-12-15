"""Asset library records, tags, favourites, removal, collections, rename, versions, exchange and tokens.

Records are real ledger jobs on disk under tmp_path. Property checks use seeded random loops, not hypothesis.
"""

import json
import random
import zipfile
from pathlib import Path

import pytest

from mrelay.project import exchange, library, logic, naming, tokens, versions


def _file(folder: Path, name: str, payload: bytes) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    path.write_bytes(payload)
    return path


def _asset(root: Path, name: str, payload: bytes | None = None) -> str:
    source = _file(root.parent / "src", name, payload if payload is not None else name.encode() * 8)
    return logic.store_asset(root, source)["id"]


def test_media_kind_follows_suffix():
    assert library.media_kind("a.PNG") == "image"
    assert library.media_kind("b.glb") == "model"
    assert library.media_kind("c.mov") == "video"
    assert library.media_kind("d.exr") == "other"


def test_ids_from_refuses_empty_and_malformed():
    with pytest.raises(ValueError):
        library.ids_from("  ")
    with pytest.raises(ValueError):
        library.ids_from("not-an-id")
    assert library.ids_from("a" * 16 + "," + "a" * 16 + "\n" + "b" * 16) == ["a" * 16, "b" * 16]


def test_clean_tag_rules():
    assert library.clean_tag("  red   wood ") == "red wood"
    for bad in ("", " ", "x" * 41, "a\x07b"):
        with pytest.raises(ValueError):
            library.clean_tag(bad)


def test_tags_add_remove_set_dedupe_case_insensitively(tmp_path):
    root = tmp_path / "p"
    ident = _asset(root, "t.png")
    library.change_tags(root, [ident], ["Wood", "wood", "metal"], "add")
    assert library.get(root, ident)["tags"] == ["Wood", "metal"]
    library.change_tags(root, [ident], ["WOOD"], "remove")
    assert library.get(root, ident)["tags"] == ["metal"]
    library.change_tags(root, [ident], ["glass", "Glass"], "set")
    assert library.get(root, ident)["tags"] == ["glass"]
    with pytest.raises(ValueError):
        library.change_tags(root, [ident], [], "add")
    with pytest.raises(ValueError):
        library.change_tags(root, [ident], ["x"], "unknown")


def test_tag_limit_is_enforced(tmp_path):
    root = tmp_path / "p"
    ident = _asset(root, "t.png")
    with pytest.raises(ValueError):
        library.change_tags(root, [ident], [f"t{i}" for i in range(library.TAGS_MAX + 1)], "add")


def test_favourite_and_remove_restore_purge_cycle(tmp_path):
    root = tmp_path / "p"
    keep = _asset(root, "keep.png")
    gone = _asset(root, "gone.png")
    library.set_favorite(root, [keep], True)
    assert library.get(root, keep)["favorite"] is True
    library.remove(root, [gone])
    assert [r["id"] for r in library.records(root)] == [keep]
    assert [r["id"] for r in library.records(root, removed=True)] == [gone]
    library.restore(root, [gone])
    assert gone in [r["id"] for r in library.records(root)]
    library.remove(root, [gone])
    folder = root / "jobs" / gone
    assert library.purge(root, [keep]) == []  # live assets are never purged
    assert folder.exists()
    assert library.purge(root, [gone]) == [gone]
    assert not folder.exists()
    assert gone not in [r["id"] for r in library.records(root, removed=None)]


def test_purge_removes_collection_links(tmp_path):
    root = tmp_path / "p"
    ident = _asset(root, "x.png")
    entry = library.create_collection(root, "Shelf")
    library.change_members(root, entry["id"], [ident])
    library.remove(root, [ident])
    library.purge(root, [ident])
    assert library.read_store(root)["collections"][entry["id"]]["members"] == []


def test_folder_collection_membership_and_smart_query(tmp_path):
    root = tmp_path / "p"
    image = _asset(root, "a.png")
    model = _asset(root, "b.glb", b"glTF-bytes" * 4)
    library.set_favorite(root, [image], True)
    library.change_tags(root, [image], ["hero"], "add")
    folder = library.create_collection(root, "Props")
    library.change_members(root, folder["id"], [model])
    assert [r["id"] for r in library.collection_members(root, folder["id"])] == [model]
    smart = library.create_collection(root, "Fav images", kind="smart", query="media=image;favorite=1")
    assert [r["id"] for r in library.collection_members(root, smart["id"])] == [image]
    tagged = library.create_collection(root, "Hero", kind="smart", query="tag=HERO")
    assert [r["id"] for r in library.collection_members(root, tagged["id"])] == [image]
    with pytest.raises(ValueError):
        library.change_members(root, smart["id"], [model])
    library.delete_collection(root, folder["id"])
    assert folder["id"] not in library.read_store(root)["collections"]
    assert library.get(root, model)["id"] == model


@pytest.mark.parametrize("text", ["media=video2", "colour=red", "favorite=maybe", "novalue"])
def test_query_parser_refuses_unknown_terms(text):
    with pytest.raises(ValueError):
        library.parse_query(text)


def test_property_smart_query_partitions_live_and_removed(tmp_path):
    rng = random.Random(7)
    root = tmp_path / "p"
    ids = [_asset(root, f"n{i}.png", bytes([i]) * 9) for i in range(12)]
    for ident in ids:
        if rng.random() < 0.4:
            library.remove(root, [ident])
        if rng.random() < 0.5:
            library.set_favorite(root, [ident], True)
    live = {r["id"] for r in library.records(root)}
    fav = library.create_collection(root, "fav", kind="smart", query="favorite=1")
    got = {r["id"] for r in library.collection_members(root, fav["id"])}
    assert got == {r["id"] for r in library.records(root) if r["favorite"]}
    assert got <= live
    gone = library.create_collection(root, "gone", kind="smart", query="removed=1")
    assert {r["id"] for r in library.collection_members(root, gone["id"])} == set(ids) - live


def test_pending_inbox_lists_only_unrecorded_files(tmp_path):
    root = tmp_path / "p"
    logic.ensure(root)
    (root / "inbox" / "new.png").write_bytes(b"pixels")
    assert [p.name for p in library.pending_inbox(root)] == ["new.png"]
    logic.ingest_inbox(root)
    assert library.pending_inbox(root) == []


def test_rename_pattern_and_find_replace_render():
    assert naming.render("shot", 3, pattern="{name}_{n:03d}") == "shot_003"
    assert naming.render("old wood", 1, find="old", replace_with="new") == "new wood"
    assert naming.render("a", 1, find="a", replace_with="b", pattern="{name}-{n}") == "b-1"
    with pytest.raises(ValueError):
        naming.render("a", 1, pattern="{name.__class__}")
    with pytest.raises(ValueError):
        naming.render("a", 1, pattern="{name")
    with pytest.raises(ValueError):
        naming.render("a", 1, pattern="\x00")


def test_rename_apply_conflicts_and_undo(tmp_path):
    root = tmp_path / "p"
    first = _asset(root, "a.png", b"1" * 9)
    second = _asset(root, "b.png", b"2" * 9)
    records = library.records(root)
    changes, reasons = naming.plan(records, pattern="shot-{n}")
    assert reasons == {} and [c["after"] for c in changes] == ["shot-1", "shot-2"]
    batch = naming.apply(root, changes)
    assert library.get(root, first)["name"] == "shot-1"
    assert library.get(root, first)["name_revision"] == 1
    # A clash with a name that exists and is not part of the batch is reported, and apply refuses.
    third = _asset(root, "c.png", b"3" * 9)
    library.update(root, third, {"name": "shot-2"})
    _, reasons = naming.plan(library.records(root), find="shot-1", replace_with="shot-2")
    assert first in reasons and third not in reasons
    with pytest.raises(ValueError):
        naming.apply(root, [{"id": first, "before": "shot-1", "after": "shot-2", "revision": 1}])
    skipped = naming.undo(root, batch)
    assert skipped == []
    assert library.get(root, first)["name"] == "a.png"
    assert library.get(root, second)["name"] == "b.png"
    assert naming.undo(root, batch) == []  # a second undo finds nothing pending


def test_rename_undo_skips_assets_renamed_since(tmp_path):
    root = tmp_path / "p"
    ident = _asset(root, "a.png", b"x" * 9)
    changes, _ = naming.plan(library.records(root), pattern="one-{n}")
    batch = naming.apply(root, changes)
    library.update(root, ident, {"name": "moved-later.png", "name_revision": 9})
    assert naming.undo(root, batch) == [ident]
    assert library.get(root, ident)["name"] == "moved-later.png"


def test_version_group_history_compare_and_reuse(tmp_path):
    root = tmp_path / "p"
    base = _asset(root, "v.png", b"base" * 4)
    src = _file(tmp_path / "s2", "v2.png", b"other" * 4)
    versions.save_as_version(
        root, base, src, params={"seed": 1, "steps": 20}, op="generation.image", guard=None
    )
    src3 = _file(tmp_path / "s3", "v3.png", b"third" * 4)
    newest = versions.save_as_version(
        root, base, src3, params={"seed": 2, "steps": 20}, op="generation.image", guard=None
    )
    chain = versions.history(root, base)
    assert [r["version"] for r in chain] == [1, 2, 3]
    assert {r["group"] for r in chain[1:]} == {base}
    diff = versions.compare(root, base, newest["id"])
    assert diff["same_file"] is False
    assert diff["params_changed"]["seed"] == {"before": None, "after": 2}
    assert versions.reuse_params(root, newest["id"]) == {"seed": 2, "steps": 20}
    with pytest.raises(ValueError):
        versions.save_as_version(root, base, src3, params={"bad": object()}, op="x", guard=None)


def test_export_folder_and_zip_roundtrip_metadata(tmp_path):
    root = tmp_path / "p"
    ident = _asset(root, "Chair:1.png", b"chair" * 6)
    library.change_tags(root, [ident], ["furniture"], "add")
    library.set_favorite(root, [ident], True)
    records = library.records(root)
    written, cancelled = exchange.export_folder(root, records, root / "exports" / "folder")
    assert not cancelled and written[0].name == "Chair_1.png"
    _, stopped = exchange.export_folder(root, records, root / "exports" / "cancel", cancelled=lambda: True)
    assert stopped is True and list((root / "exports" / "cancel").glob("*")) == []
    bundle, count = exchange.export_zip(root, records, root / "exports" / "bundle.zip")
    assert count == 1

    target = tmp_path / "other"
    logic.ensure(target)
    (target / "inbox" / "unrelated.png").write_bytes(b"someone else's pending file")
    entries = exchange.read_bundle(bundle, target / "staging" / "one", guard=None)
    assert entries[0]["tags"] == ["furniture"]
    added = [logic.store_asset(target, Path(e["staged"])) for e in entries]
    assert exchange.apply_bundle_metadata(target, entries, added) == 1
    restored = library.records(target)[0]
    assert restored["favorite"] is True and restored["tags"] == ["furniture"]
    # Bundle files never go through the inbox: an unrelated pending file stays pending.
    assert [p.name for p in library.pending_inbox(target)] == ["unrelated.png"]
    assert [r["name"] for r in library.records(target)] == ["Chair_1.png"]


def test_bundle_refuses_unlisted_or_tampered_members(tmp_path):
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as bundle:
        bundle.writestr("manifest.json", json.dumps({"assets": []}))
        bundle.writestr("evil.png", b"x")
    with pytest.raises(ValueError):
        exchange.read_bundle(bad, tmp_path / "inbox", guard=None)
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(tampered, "w") as bundle:
        bundle.writestr(
            "manifest.json",
            json.dumps({"assets": [{"file": "a.png", "sha256": "0" * 64}]}),
        )
        bundle.writestr("a.png", b"pixels")
    with pytest.raises(ValueError):
        exchange.read_bundle(tampered, tmp_path / "inbox2", guard=None)
    assert not any((tmp_path / "inbox2").glob("*"))


def test_relink_finds_moved_copy_by_hash_and_copies_inside(tmp_path):
    root = tmp_path / "p"
    ident = _asset(root, "moved.png", b"moved" * 5)
    record = library.get(root, ident)
    Path(record["result"]).unlink()
    assert [r["id"] for r in exchange.missing(library.records(root))] == [ident]
    elsewhere = _file(tmp_path / "elsewhere" / "deep", "moved.png", b"moved" * 5)
    _file(tmp_path / "elsewhere", "moved.png", b"different")
    matches = exchange.relink_matches(library.records(root), tmp_path / "elsewhere")
    assert matches == {ident: elsewhere}
    exchange.relink(root, matches)
    fixed = library.get(root, ident)
    assert Path(fixed["result"]).is_file()
    assert Path(fixed["result"]).is_relative_to(root)


def test_prompt_tokens_resolve_names_and_report_unknowns(tmp_path):
    records = [
        {"id": "a" * 16, "name": "Oak Table", "media": "image", "removed_at": ""},
        {"id": "b" * 16, "name": "Gone", "media": "image", "removed_at": "2026-01-01"},
    ]
    refs, unknown = tokens.resolve("use @{oak table} and @Gone and @Chair", records)
    assert [r["id"] for r in refs] == ["a" * 16]
    assert unknown == ["Gone", "Chair"]
    assert [t.name for t in tokens.find("x @a y @{b c}")] == ["a", "b c"]
    stemmed, _ = tokens.resolve(
        "@{oak table}", [{"id": "c" * 16, "name": "Oak Table.png", "media": "image", "removed_at": ""}]
    )
    assert [r["id"] for r in stemmed] == ["c" * 16]


def test_prompt_token_property_random_text_never_raises():
    rng = random.Random(3)
    alphabet = "@{} ab\n"
    for _ in range(300):
        text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 40)))
        for token in tokens.find(text):
            assert text[token.start : token.end].startswith("@")


def test_reference_limit_states():
    assert tokens.check_limit(2, 3) == "ok"
    assert tokens.check_limit(4, 3) == "over"
    assert tokens.check_limit(9, None) == "none"
    with pytest.raises(ValueError):
        tokens.check_limit(1, 0)

from mrelay.project import catalogs


def test_a_new_catalog_is_added_once_and_the_rest_stays(tmp_path):
    file = tmp_path / catalogs.FILE
    before = "# mine\n\nVERSION 1\n\n11111111-2222-3333-4444-555555555555:道具/杯子:道具-杯子"
    file.write_text(before, encoding="utf-8")
    ident = catalogs.ensure(tmp_path, "MRelay/材质/头发")
    assert catalogs.ensure(tmp_path, "MRelay/材质/头发") == ident
    assert file.read_text(encoding="utf-8").splitlines() == [
        *before.splitlines(),
        f"{ident}:MRelay/材质/头发:MRelay-材质-头发",
    ]
    assert catalogs.ensure(tmp_path, "道具/杯子") == "11111111-2222-3333-4444-555555555555"


def test_a_library_without_catalogs_gets_a_file_blender_reads(tmp_path):
    ident = catalogs.ensure(tmp_path, "MRelay/布光")
    text = (tmp_path / catalogs.FILE).read_text(encoding="utf-8")
    assert "\nVERSION 1\n" in text
    assert catalogs.read(tmp_path) == {"MRelay/布光": ident}

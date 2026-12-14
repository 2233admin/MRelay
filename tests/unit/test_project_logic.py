import pytest
from project import logic


def png(path, data=b"\x89PNG-one"):
    path.write_bytes(data)
    return path


def test_bad_job_ids_rejected(tmp_path):
    for ident in ("../x", "XYZ", "a" * 15, "a" * 17):
        with pytest.raises(ValueError, match="无效任务编号"):
            logic.job_folder(tmp_path, ident)


def test_inbox_ingest_copies_once_and_skips_partials(tmp_path):
    logic.ensure(tmp_path)
    png(tmp_path / "inbox" / "a.png")
    png(tmp_path / "inbox" / "b.png.partial.download")
    (tmp_path / "inbox" / "c.png").symlink_to(tmp_path / "inbox" / "a.png")
    first = logic.ingest_inbox(tmp_path)
    assert [job["name"] for job in first] == ["a.png"]
    assert logic.ingest_inbox(tmp_path) == []
    jobs = logic.list_jobs(tmp_path)
    assert len(jobs) == 1 and jobs[0]["status"] == "done" and jobs[0]["kind"] == "asset"
    assert logic.importable_result(tmp_path, jobs[0]["id"]).name == "input.png"


def test_store_asset_rejects_unsupported_format(tmp_path):
    logic.ensure(tmp_path)
    text = tmp_path / "notes.txt"
    text.write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="格式不支持"):
        logic.store_asset(tmp_path, text)


def test_project_file_stays_inside_root(tmp_path):
    logic.ensure(tmp_path)
    png(tmp_path / "pic.png")
    assert logic.project_file(tmp_path, "pic.png").name == "pic.png"
    outside = png(tmp_path.parent / "outside-m1.png")
    try:
        with pytest.raises(ValueError, match="不在项目内"):
            logic.project_file(tmp_path, str(outside))
        with pytest.raises(ValueError, match="不在项目内"):
            logic.project_file(tmp_path, "../outside-m1.png")
    finally:
        outside.unlink()


def test_result_lookup_rejects_missing_and_unsupported(tmp_path):
    logic.ensure(tmp_path)
    ident, folder = logic.new_asset_folder(tmp_path)
    blend = folder / "x.blend"
    blend.write_bytes(b"BLENDER")
    logic.record_asset(folder, ident, blend)
    with pytest.raises(ValueError, match="不支持此格式"):
        logic.importable_result(tmp_path, ident)
    with pytest.raises(ValueError, match="未找到结果"):
        logic.importable_result(tmp_path, "0" * 16)

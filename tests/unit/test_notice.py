from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LINE = "Additional terms: see " + "NOTICE"


def test_the_add_on_carries_the_same_notice_as_the_repository():
    assert (ROOT / "NOTICE").read_text("utf8") == (ROOT / "src/mrelay/NOTICE").read_text("utf8")


def test_our_own_files_say_where_the_terms_are():
    for file in (ROOT / "src/mrelay/asset").glob("*.py"):
        text = file.read_text("utf8")
        assert LINE in text[:300], f"{file.name}：第二行要写 “# {LINE}”；是别人的代码就别放在这个文件夹"


def test_code_by_others_does_not_get_our_terms():
    for folder in ("src/mrelay/infheart", "src/mrelay/character/groom/qinglong", "rust/crates"):
        for file in (ROOT / folder).rglob("*.[pr][ys]"):
            assert LINE not in file.read_text("utf8", "replace")[:300], file

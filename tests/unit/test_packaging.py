"""What a fresh clone must contain for the Studio to load."""

import csv
import hashlib
import importlib.util
import json
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STUDIO = ROOT / "src" / "mrelay" / "infheart"

_spec = importlib.util.spec_from_file_location("restore_assets", ROOT / "tools" / "restore_assets.py")
restore_assets = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(restore_assets)

_spec = importlib.util.spec_from_file_location("build_rust", ROOT / "tools" / "build_rust.py")
build_rust = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_rust)

# Left out on purpose: dependencies now ship as wheels, `forma` and the original README are not used.
SKIPPED = ("External/", "README.md", "READMECN.md")


def test_every_original_file_is_present():
    index = ROOT / "docs" / "provenance" / "原包文件索引.csv"
    with index.open(encoding="utf-8-sig", newline="") as f:
        paths = [row["原包相对路径"] for row in csv.DictReader(f)]
    missing = {p for p in paths if not p.startswith(SKIPPED) and not (STUDIO / p).is_file()}
    assert missing <= set(restore_assets.ASSETS)


def test_bundled_agent_config_is_complete():
    config = json.loads((STUDIO / "src/studio/agent/agent_config.json").read_text(encoding="utf-8"))
    sections = "agents mcp_servers mcp_runtime web request skills role_bar generation_routing blender_tools"
    assert all(isinstance(config[key], dict) for key in sections.split())
    assert config["system_prompt"] and "providers" not in config


def test_restore_rejects_a_changed_file(tmp_path, monkeypatch):
    monkeypatch.setattr(restore_assets, "TARGET", tmp_path / "target")
    fake = tmp_path / "source" / restore_assets.ASSETS[0]
    fake.parent.mkdir(parents=True)
    fake.write_bytes(b"BLENDER")
    assert restore_assets.restore(tmp_path / "source") == list(restore_assets.ASSETS)
    assert not (tmp_path / "target").exists()


def test_backend_and_operations_do_not_share_blender_names():
    """Blender keeps one class or property per name, so a shared one silently replaces the other."""
    import re

    pattern = re.compile(
        r"^\s*(?:class (MR\w+)\(|bpy\.types\.(\w+\.mr\w+) *=|bl_idname *= *['\"](mrelay\.\w+)['\"])", re.M
    )

    def names(paths):
        found = (m for p in paths for m in pattern.findall(p.read_text(encoding="utf-8-sig")))
        return {next(filter(None, groups)) for groups in found}

    package = ROOT / "src" / "mrelay"
    backend = names((STUDIO / "native").rglob("*.py")) | names([STUDIO / "src/ui/internal_header.py"])
    own = names(p for p in package.rglob("*.py") if STUDIO not in p.parents)
    assert len(backend) > 100 and len(own) > 20
    assert not backend & own


def test_manifest_fits_blenders_limits():
    """`blender --command extension build` rejects longer texts."""
    manifest = tomllib.loads((ROOT / "src/mrelay/blender_manifest.toml").read_text(encoding="utf-8"))
    for text in (manifest["tagline"], *manifest["permissions"].values()):
        assert len(text) <= 64 and text[-1].isalnum(), text


def test_shipped_wheels_match_manifest_and_checksums():
    package = ROOT / "src" / "mrelay"
    manifest = tomllib.loads((package / "blender_manifest.toml").read_text(encoding="utf-8"))
    listed = {Path(wheel).name for wheel in manifest["wheels"]}
    lines = (package / "wheels" / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    sums = {name: digest for digest, name in (line.split() for line in lines)}
    actual = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (package / "wheels").glob("*.whl")}
    assert listed == set(actual)
    assert sums == actual


def test_shipped_rust_programs_are_built_from_this_source():
    """The extension ships the committed programs: a change to rust/ alone reaches nobody."""
    stamp = build_rust.source_stamp()
    records = {name: build_rust.BIN / name / "SOURCE" for name in build_rust.PLATFORMS}
    stale = [name for name, p in records.items() if not p.is_file() or p.read_text().strip() != stamp]
    assert not stale, (
        f"rust/ 改过了，但 src/mrelay/bin/ 里 {', '.join(stale)} 的程序还是旧的。更新办法：\n"
        "  1. 推送分支并开 PR，等 rust 工作流在 Windows 和 Linux 上编完\n"
        "  2. gh run download <运行号> -D <空目录>\n"
        "  3. python tools/build_rust.py --from <该目录>，提交 src/mrelay/bin/"
    )


def test_shipped_rust_programs_match_checksums():
    lines = (build_rust.BIN / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    sums = {name: digest for digest, name in (line.split() for line in lines)}
    actual = {
        p.relative_to(build_rust.BIN).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in build_rust.BIN.glob("*/*")
    }
    assert sums == actual


def test_timezone_database_ships_for_windows():
    """Blender 5.3's Windows Python has neither system zone files nor `tzdata`."""
    from importlib import resources

    zone = resources.files("tzdata") / "zoneinfo" / "Asia" / "Shanghai"
    assert "wheels" in str(zone) and zone.read_bytes()[:4] == b"TZif"

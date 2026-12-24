# SPDX-License-Identifier: GPL-3.0-only
"""Copy missing Studio assets back from an installed Studio, or from an extension zip.

python tools/restore_assets.py PATH

Only files listed in docs/provenance and matching its SHA256 are written.
"""

import csv
import hashlib
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "src" / "mrelay" / "infheart"
ASSETS = (
    "assets/blend/hdr.blend",
    "src/color_grade/resource/CN/default/default.blend",
    "src/color_grade/resource/EN/Default/default.blend",
)


def expected() -> dict[str, str]:
    index = ROOT / "docs" / "provenance" / "原包文件索引.csv"
    with index.open(encoding="utf-8-sig", newline="") as f:
        return {row["原包相对路径"]: row["SHA256"] for row in csv.DictReader(f)}


def candidates(source: Path):
    """(path inside the source, reader) for every .blend file."""
    if source.is_dir():
        for path in source.rglob("*.blend"):
            yield path.relative_to(source).as_posix(), path.read_bytes
    else:
        with zipfile.ZipFile(source) as archive:
            for name in archive.namelist():
                if name.endswith(".blend"):
                    yield name, lambda name=name: archive.read(name)


def restore(source: Path) -> list[str]:
    hashes = expected()
    missing = [a for a in ASSETS if not (TARGET / a).is_file()]
    for name, read in candidates(source):
        for asset in [a for a in missing if name.endswith(a)]:
            data = read()
            if hashlib.sha256(data).hexdigest() != hashes[asset]:
                print("SHA256 不符，跳过", name)
                continue
            (TARGET / asset).parent.mkdir(parents=True, exist_ok=True)
            (TARGET / asset).write_bytes(data)
            missing.remove(asset)
            print("已恢复", asset)
    return missing


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    left = restore(Path(sys.argv[1]).expanduser())
    for asset in left:
        print("仍缺", asset)
    raise SystemExit(bool(left))

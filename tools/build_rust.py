# SPDX-License-Identifier: GPL-3.0-only
"""Build rust/ for this machine and put it into the extension: python tools/build_rust.py

The extension ships the committed programs, so each platform folder records the source it was built from
(SOURCE) and tests/unit fails when rust/ has moved on. --from puts CI's builds of all platforms in place.
"""

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT / "src" / "mrelay" / "bin"
# macOS is not kept up (bin/macos-arm64 stays as it last was); a Mac user can build it with this script.
PLATFORMS = ("linux-x64", "windows-x64")


def source_stamp() -> str:
    """Fingerprint of what the programs are compiled from. Line endings do not count: checkouts differ."""
    rust = ROOT / "rust"
    files = [rust / "Cargo.toml", rust / "Cargo.lock"]
    for path in (rust / "crates").rglob("*"):
        if path.is_file() and not {"tests", "__pycache__"} & set(path.relative_to(rust).parts):
            files.append(path)
    digest = hashlib.sha256()
    for name, path in sorted((p.relative_to(rust).as_posix(), p) for p in files):
        data = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"{name}\0{len(data)}\0".encode() + data)
    return digest.hexdigest()


def take(downloads: Path):
    """Copy the platform folders found under `downloads` (the artifacts of the rust workflow) into bin/."""
    found = {p.name: p for p in downloads.rglob("*") if p.is_dir() and p.name in PLATFORMS}
    if missing := [p for p in PLATFORMS if p not in found]:
        raise SystemExit(f"{downloads} 里缺少 {', '.join(missing)}：两个平台的产物都要下载")
    stamp = source_stamp()
    for name, folder in found.items():
        built_from = folder / "SOURCE"
        if not built_from.is_file() or built_from.read_text().strip() != stamp:
            raise SystemExit(f"{name} 的产物不是用现在的 rust/ 编的：确认下载的是最新提交那次运行")
    for name, folder in found.items():
        shutil.copytree(folder, BIN / name, dirs_exist_ok=True)
    write_sums(BIN)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BIN, help="folder that gets <platform>/")
    parser.add_argument(
        "--from", dest="downloads", type=Path, help="take CI's builds from this folder, no compile"
    )
    args = parser.parse_args()
    if args.downloads:
        take(args.downloads)
        return
    command = ["cargo", "build", "--release", "--locked", "-p", "rust-blender-mcp", "-p", "bmcp-bridge"]
    subprocess.run(command, cwd=ROOT / "rust", check=True)
    meta = subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        cwd=ROOT / "rust", check=True, capture_output=True, text=True,
    )  # fmt: skip
    built = Path(json.loads(meta.stdout)["target_directory"]) / "release"
    system = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    arch = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    library, module, exe = {
        "windows": ("bmcp_bridge.dll", "bmcp_bridge.pyd", ".exe"),
        "macos": ("libbmcp_bridge.dylib", "bmcp_bridge.so", ""),
        "linux": ("libbmcp_bridge.so", "bmcp_bridge.so", ""),
    }[system]
    target = args.out / f"{system}-{arch}"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built / f"rust-blender-mcp{exe}", target)
    shutil.copy2(built / library, target / module)
    (target / "SOURCE").write_text(source_stamp() + "\n", newline="\n")
    write_sums(args.out)
    print(target)


def write_sums(folder: Path):
    files = sorted(p for p in folder.glob("*/*") if p.is_file())
    lines = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(folder).as_posix()}" for p in files
    ]
    (folder / "SHA256SUMS").write_text("\n".join(lines) + "\n", newline="\n")


if __name__ == "__main__":
    main()

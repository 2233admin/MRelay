# SPDX-License-Identifier: GPL-3.0-only
"""Build rust/ for this machine and put it into the extension: python tools/build_rust.py"""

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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=BIN, help="folder that gets <platform>/")
    args = parser.parse_args()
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

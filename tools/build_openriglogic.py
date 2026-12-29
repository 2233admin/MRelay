# SPDX-License-Identifier: GPL-3.0-only
"""Build Epic's OpenRigLogic Python modules for this machine as a wheel: python tools/build_openriglogic.py

Needs a C++ compiler, git, and `pip install cmake ninja wheel "swig<4.3"`. Run it with the
Python version Blender has (3.13). Arguments after -- go to CMake, for instance to name
another compiler. The sources are used unchanged.
"""

import argparse
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = "https://github.com/EpicGames/OpenRigLogic.git"
COMMIT = "d3d329bbd6992ac38adc1c1b24203ceb998f75c0"  # branch 5.8
VERSION = "13.2.9"  # RL_VERSION in its CMakeLists.txt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "src" / "mrelay" / "wheels")
    parser.add_argument("--work", type=Path, help="build folder to keep; a temporary one otherwise")
    parser.add_argument("cmake", nargs="*", help="more CMake arguments, after --")
    args = parser.parse_args()
    if args.work:
        args.work.mkdir(parents=True, exist_ok=True)
        build(args.work.resolve(), args.out.resolve(), args.cmake)
    else:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
            build(Path(work), args.out.resolve(), args.cmake)


def build(work: Path, out: Path, extra: list[str]):
    def run(*command, cwd=work):
        subprocess.run([str(c) for c in command], cwd=cwd, check=True)

    source, made = work / "source", work / "build"
    if not source.is_dir():
        run("git", "init", "-q", source)
        run("git", "fetch", "-q", "--depth", "1", SOURCE, COMMIT, cwd=source)
        run("git", "checkout", "-q", "FETCH_HEAD", cwd=source)
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    options = {
        "CMAKE_BUILD_TYPE": "Release",
        "Python3_EXECUTABLE": sys.executable,
        "Python3_ROOT_DIR": sys.base_prefix,
        "RL_BUILD_PYTHON_WRAPPER": version,
        "RL_BUILD_TESTS": "OFF",
        "RL_BUILD_BENCHMARKS": "OFF",
        "RL_BUILD_EXAMPLES": "OFF",
    }
    run("cmake", "-S", source, "-B", made, "-G", "Ninja", *(f"-D{k}={x}" for k, x in options.items()), *extra)
    run("cmake", "--build", made, "--target", "py3dna", "py3riglogic")

    pack = work / "wheel"
    shutil.rmtree(pack, ignore_errors=True)
    info = pack / f"openriglogic-{VERSION}.dist-info"
    info.mkdir(parents=True)
    for name in ("dna", "riglogic"):
        folder = made / "python" / name
        shutil.copy2(folder / f"{name}.py", pack)
        # On Linux and macOS this name is a link to the versioned file; copying follows it.
        module = f"_py3{name}{VERSION.replace('.', '_')}"
        library = next(p for p in folder.glob(f"{module}.*") if p.name in (f"{module}.pyd", f"{module}.so"))
        shutil.copy2(library, pack)
    shutil.copy2(source / "LICENSE", info)
    system = {"win32": "win_amd64", "darwin": "macosx_11_0_arm64"}.get(sys.platform, "manylinux_2_35_x86_64")
    if sys.platform.startswith("linux") and platform.machine() != "x86_64":
        raise SystemExit("only x86_64 Linux is shipped")
    tag = f"cp{version.replace('.', '')}"
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: openriglogic\nVersion: {VERSION}\n"
        "Summary: MetaHuman DNA and RigLogic by Epic Games\n"
        "Home-page: https://github.com/EpicGames/OpenRigLogic\nLicense: MIT\nLicense-File: LICENSE\n"
    )
    (info / "WHEEL").write_text(
        f"Wheel-Version: 1.0\nGenerator: mrelay\nRoot-Is-Purelib: false\nTag: {tag}-{tag}-{system}\n"
    )
    out.mkdir(parents=True, exist_ok=True)
    run(sys.executable, "-m", "wheel", "pack", pack, "--dest-dir", out)


if __name__ == "__main__":
    main()

# solve.sh <in.blend> <out folder>: solve on the GPU with the add-on's own debug/solve.py, which only knows Linux.
set -e
PPF=${PPF_HOME:-D:/tools/ppf}
export PPF_BLENDER_BIN=${PPF_BLENDER_BIN:-D:/tools/blender-5.3.1-windows-x64/blender.exe}
cd "$PPF/src/blender_addon/debug"
sed -e 's/if not sys.platform.startswith("linux"):/if False:/' -e 's/"connect_linux_native"/"connect_win_native"/' \
    -e 's/if not bh.ensure_display():/if False:/' -e 's/PPF_LINUX_NATIVE_NO_SPAWN/PPF_WIN_NATIVE_NO_SPAWN/' solve.py > solve_win.py
python solve_win.py --blend "$1" --device GPU --gpu-backend CUDA --solver-root "$PPF/solver" --out "$2" --finished

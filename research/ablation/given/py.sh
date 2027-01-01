# Blender's Python: bash py.sh SCRIPT ...   (one at a time)
W="$(cd "$(dirname "$0")" && pwd -W 2>/dev/null || pwd)"
export PYTHONPATH='@SITE@' PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2
export TEMP="$W/tmp" TMP="$W/tmp" TMPDIR="$W/tmp"
export BLENDER_USER_RESOURCES="$W/tmp/resources" BLENDER_USER_CONFIG="$W/tmp/config" BLENDER_USER_EXTENSIONS="$W/tmp/extensions"
mkdir -p "$TEMP" "$BLENDER_USER_RESOURCES" "$BLENDER_USER_CONFIG" "$BLENDER_USER_EXTENSIONS"
exec '@PYTHON@' "$@"

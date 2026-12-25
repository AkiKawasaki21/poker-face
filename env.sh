# source this first:  source env.sh
# Keeps Python, the environment and all caches inside this folder,
# and caps threads because the machine is shared with another job.
if [ -n "$ZSH_VERSION" ]; then _here="${(%):-%x}"; else _here="${BASH_SOURCE[0]}"; fi
export PF_ROOT="$(cd "$(dirname "$_here")" && pwd)"
export UV_PYTHON_INSTALL_DIR="$PF_ROOT/.python"
export UV_PYTHON_BIN_DIR="$PF_ROOT/.python/bin"
export UV_TOOL_DIR="$PF_ROOT/.tools/uv"
export UV_CACHE_DIR="$PF_ROOT/.cache/uv"
export UV_PYTHON_PREFERENCE=only-managed
export XDG_CACHE_HOME="$PF_ROOT/.cache"
export MPLCONFIGDIR="$PF_ROOT/.cache/matplotlib"
export TORCH_HOME="$PF_ROOT/.cache/torch"
export PYTHONPYCACHEPREFIX="$PF_ROOT/.cache/pycache"
export TMPDIR="$PF_ROOT/.cache/tmp"; mkdir -p "$TMPDIR"
export PF_THREADS=4
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1

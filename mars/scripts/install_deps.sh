#!/usr/bin/env bash
# flashinfer-mars 依赖安装脚本（离线感知）。
#
# 用法：
#   bash mars/scripts/install_deps.sh                 # 自动探测 wheelhouse
#   bash mars/scripts/install_deps.sh --wheelhouse <dir> --venv <dir>
#
# 口径（mars-hpcc-github §6A.6 / offline-build）：
#   - 真卡机离线：pip install --no-index --find-links <wheelhouse>
#   - 依赖单一事实源：mars/requirements.txt（精确版本）
#   - torch 为 mars 构建 wheel（本地版本段含 SDK 标识）；apache-tvm-ffi 为
#     tvm-ffi-mars abi3 wheel。两者不在公共 PyPI 索引，必须由 wheelhouse 提供。
set -eu

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
REQ="$REPO/mars/requirements.txt"

WHEELHOUSE="${FI_WHEELHOUSE:-}"
VENV="${FI_VENV:-$HOME/fa-venv}"

while [ $# -gt 0 ]; do
    case "$1" in
        --wheelhouse) WHEELHOUSE="$2"; shift 2 ;;
        --venv)       VENV="$2";       shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done

# wheelhouse 自动探测（常见位置）
if [ -z "$WHEELHOUSE" ]; then
    for cand in "$HOME/fi-wheels" "$HOME/wheelhouse" "/home/test/fi-wheels" "/home/test/wheelhouse"; do
        [ -d "$cand" ] && { WHEELHOUSE="$cand"; break; }
    done
fi

PY="$VENV/bin/python"
[ -x "$PY" ] || { echo "FATAL: venv python not found: $PY (use --venv)" >&2; exit 2; }

echo "== flashinfer-mars deps install =="
echo "venv:       $VENV"
echo "wheelhouse: ${WHEELHOUSE:-<none — will try online index>}"
echo "requirements: $REQ"

if [ -n "$WHEELHOUSE" ] && [ -d "$WHEELHOUSE" ]; then
    # 离线：仅本地 wheelhouse，禁网
    "$PY" -m pip install --no-index --find-links "$WHEELHOUSE" -r "$REQ"
else
    echo "WARN: no wheelhouse found; falling back to default index (online only)" >&2
    "$PY" -m pip install -r "$REQ"
fi

# 安装后自检：import 链 + 版本
"$PY" - <<'EOF'
import torch, numpy, ninja  # noqa: F401
import tvm_ffi
print("torch:", torch.__version__)
print("tvm_ffi:", getattr(tvm_ffi, "__version__", "?"))
print("numpy:", __import__("numpy").__version__)
print("deps OK")
EOF
echo "== done =="

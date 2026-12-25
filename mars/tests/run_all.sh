#!/usr/bin/env bash
# flashinfer-mars functional test runner (one-click).
#
# Usage:
#   bash mars/tests/run_all.sh            # full closed loop (GPU1 + lock)
#   FI_TEST_GPU=0 bash mars/tests/run_all.sh
#
# What it does (relative to the repo root, resolved via $HERE/../..):
#   0) env probe: python/torch/flashinfer/tvm_ffi imports; ht-smi snapshot
#   1) track 1 (torch reference): attention kernel family + AOT fatbin +
#      tvm-ffi FFI + extended sampling — every case must PASS (or SKIP with
#      a documented reason); gating probes run as OBSERVATION items with
#      registered expected statuses (deviation = regression).
#   2) track 2 (vendor oracle, CONDITIONAL): if the vendor reference wheel
#      is present (FI_VENDOR_INSTALL, default /home/test/venv-fi-vendor),
#      run the same suite against it and bit-compare dumped outputs on
#      comparable cases. Skipped with a reason when absent.
#
# Conditions / skips (documented):
#   - aot_jit_fallback: needs FI_TEST_JIT=1 (JIT compile is heavy); SKIP by
#     default — the JIT chain is covered by AGENTS.md build-time evidence.
#   - gdn_chunk default backend: SKIP when the fla package is absent
#     (capability < 8.6 default routes to fla; native fi backend is tested
#     separately as gdn_chunk_fi_sanity).
#   - track 2: skipped when the vendor reference install dir is missing.
#
# GPU discipline: GPU1 (CUDA_VISIBLE_DEVICES, overridable via FI_TEST_GPU),
# serialized through flock on FI_TEST_LOCK (default /home/test/.gpu-test.lock).
# HPCC_PATH and friends are exported automatically (override via env).
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

# --- repo layout self-check ($HERE/../.. must be the repo root) ---
if [ ! -f "$REPO/version.txt" ] || [ ! -d "$REPO/flashinfer" ]; then
    echo "FATAL: repo root self-check failed (looked in $REPO)" >&2
    exit 4
fi

# --- GPU lock (re-exec under flock; args passed explicitly) ---
LOCK="${FI_TEST_LOCK:-/home/test/.gpu-test.lock}"
if [ -z "${FI_TEST_LOCKED:-}" ] && [ -e "$LOCK" ]; then
    export FI_TEST_LOCKED=1
    exec flock -w 7200 "$LOCK" bash "$0" "$@"
fi

# --- environment ---
export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export CUDA_HOME="${CUDA_HOME:-$HOME/fa-cudir}"
export LIBRARY_PATH="$HOME/fa-cudir/lib64${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="/opt/hpcc/ompi/lib:/opt/hpcc/lib64:/opt/hpcc/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$HOME/fa-cudir/bin:/opt/hpcc/htgpu_llvm/bin:/opt/hpcc/bin:$PATH"
export HTCC_TOOLCHAIN_PROGRAM_TIMEOUT="${HTCC_TOOLCHAIN_PROGRAM_TIMEOUT:-1200}"
export CUDA_VISIBLE_DEVICES="${FI_TEST_GPU:-1}"
GPU="$CUDA_VISIBLE_DEVICES"

# python with torch (mars build): prefer the fa venv, then $FI_TORCH_VENV, then python3
PYTHON="${FI_PYTHON:-}"
if [ -z "$PYTHON" ]; then
    for cand in "$HOME/fa-venv/bin/python" "${FI_TORCH_VENV:-}/bin/python" python3; do
        [ -n "$cand" ] && command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import torch" >/dev/null 2>&1 && { PYTHON="$cand"; break; }
    done
fi
[ -n "$PYTHON" ] || { echo "FATAL: no python with torch found" >&2; exit 4; }

# flashinfer package dir under test: FI_INSTALL, else the standard install dir,
# else derive from the importable package
INSTALL="${FI_INSTALL:-}"
if [ -z "$INSTALL" ]; then
    for cand in "$HOME/fi-install" /home/test/fi-install; do
        [ -d "$cand/flashinfer" ] && { INSTALL="$cand"; break; }
    done
fi
if [ -z "$INSTALL" ]; then
    INSTALL="$("$PYTHON" -c 'import os,flashinfer; print(os.path.dirname(os.path.dirname(flashinfer.__file__)))' 2>/dev/null || true)"
fi
[ -n "$INSTALL" ] || { echo "FATAL: flashinfer package dir not found (set FI_INSTALL)" >&2; exit 4; }
FI_DEPS="${FI_TVM_FFI_DIR:-$HOME/fi-deps}"
export PYTHONPATH="$INSTALL:$FI_DEPS"

REPORT_DIR="${FI_REPORT_DIR:-/tmp/fi-test-reports}"
mkdir -p "$REPORT_DIR"
TS="$(date +%Y%m%d-%H%M%S)"

echo "=== flashinfer-mars functional test runner ==="
echo "repo:      $REPO"
echo "python:    $PYTHON ($("$PYTHON" --version 2>&1))"
echo "install:   $INSTALL"
echo "gpu:       $CUDA_VISIBLE_DEVICES (lock: $LOCK)"
echo "reports:   $REPORT_DIR"

# --- step 0: env probe ---
echo; echo "--- [0] env probe ---"
ht-smi 2>/dev/null | tail -8 || echo "(ht-smi unavailable)"
# run from a neutral cwd so a source-tree flashinfer/ in the caller's cwd
# cannot shadow the package under test via sys.path[0]
if ! (cd /tmp && "$PYTHON" - <<'EOF'
import torch, flashinfer, tvm_ffi
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
print("flashinfer:", flashinfer.__version__)
print("tvm_ffi:", getattr(tvm_ffi, "__version__", "?"))
EOF
)
then
    echo "FATAL: env probe failed" >&2
    exit 4
fi

RC_MAIN=0
# --- step 1: track 1 + gating observations ---
echo; echo "--- [1] track 1: torch-reference suite (must PASS) + gating observations ---"
timeout 5400 "$PYTHON" "$HERE/run_suite.py" --install "$INSTALL" --gpu "$GPU" \
    --gating --report "$REPORT_DIR/track1-$TS.json" 2>&1 | tee "$REPORT_DIR/track1-$TS.log"
RC_MAIN=${PIPESTATUS[0]}
echo "track1 rc=$RC_MAIN"

RC2=0
# --- step 2: track 2 vendor oracle (conditional) ---
VENDOR="${FI_VENDOR_INSTALL:-/home/test/venv-fi-vendor}"
echo; echo "--- [2] track 2: vendor oracle bit-compare (conditional) ---"
if [ -d "$VENDOR/flashinfer" ]; then
    DUMP_PORT="$REPORT_DIR/dump-port-$TS"; DUMP_VEND="$REPORT_DIR/dump-vendor-$TS"
    timeout 5400 "$PYTHON" "$HERE/run_suite.py" --install "$INSTALL" --gpu "$GPU" \
        --dump "$DUMP_PORT" --report "$REPORT_DIR/track2-port-$TS.json" >/dev/null 2>&1
    timeout 5400 "$PYTHON" "$HERE/run_suite.py" --install "$VENDOR" --gpu "$GPU" \
        --dump "$DUMP_VEND" --report "$REPORT_DIR/track2-vendor-$TS.json" >/dev/null 2>&1
    timeout 300 "$PYTHON" "$HERE/run_suite.py" --compare "$DUMP_PORT" "$DUMP_VEND" \
        --report "$REPORT_DIR/track2-compare-$TS.json" 2>&1 | tee "$REPORT_DIR/track2-compare-$TS.log" | tail -5
    RC2=${PIPESTATUS[0]}
    echo "track2 rc=$RC2 (0 = all comparable cases match)"
else
    echo "SKIP: vendor reference install not found at $VENDOR (set FI_VENDOR_INSTALL)"
    RC2=127
fi

echo; echo "=== SUMMARY ==="
echo "track1 (torch reference + FFI + AOT + sampling): rc=$RC_MAIN"
echo "track2 (vendor oracle bit-compare):              rc=$RC2"
if [ "$RC_MAIN" -ne 0 ]; then
    echo "RESULT: FAIL (track 1 regression)"
    exit 1
fi
echo "RESULT: PASS"
exit 0

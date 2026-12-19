"""Grouped AOT build driver for flashinfer-mars.

Builds the vendor AOT module matrix from source in dependency-friendly
groups so that a failure in one module does not abort the whole farm.
Run from the repository root:

    python scripts/build_aot.py [--out-dir aot-ops]

Environment (cu-bridge toolchain) must be set up beforehand; see AGENTS.md.
"""

import argparse
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.0")
os.environ.setdefault("CUCC_TARGETS", "htcore1000,htcore1500")

import torch  # noqa: E402

from flashinfer import aot as fi_aot  # noqa: E402
from flashinfer.jit import build_jit_specs  # noqa: E402
from flashinfer.jit import env as jit_env  # noqa: E402


def setup_dirs(build_dir: Path) -> None:
    jit_env.FLASHINFER_CSRC_DIR = root / "csrc"
    jit_env.FLASHINFER_INCLUDE_DIR = root / "include"
    jit_env.CUTLASS_INCLUDE_DIRS = [
        root / "3rdparty" / "hcTlass" / "include",
        root / "3rdparty" / "hcTlass" / "tools" / "util" / "include",
    ]
    # spdlog is not vendored; the JIT include path tolerates the missing dir
    # (no csrc file includes flashinfer/logging.h).
    jit_env.SPDLOG_INCLUDE_DIR = root / "flashinfer" / "data" / "spdlog" / "include"
    jit_env.FLASHINFER_WORKSPACE_DIR = build_dir
    jit_env.FLASHINFER_JIT_DIR = build_dir / "cached_ops"
    jit_env.FLASHINFER_GEN_SRC_DIR = build_dir / "generated"
    jit_env.FLASHINFER_JIT_DIR.mkdir(parents=True, exist_ok=True)
    jit_env.FLASHINFER_GEN_SRC_DIR.mkdir(parents=True, exist_ok=True)


def copy_one(name: str, out_dir: Path) -> None:
    src = jit_env.FLASHINFER_JIT_DIR / name / f"{name}.so"
    dst = out_dir / name / f"{name}.so"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=root / "aot-ops")
    ap.add_argument("--build-dir", type=Path, default=root / "build" / "aot")
    args = ap.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    setup_dirs(args.build_dir)

    print("Generating JIT specs...", flush=True)
    specs = fi_aot.gen_all_modules(
        [torch.float16, torch.bfloat16],  # f16_dtype_
        [],                               # f8_dtype_ (fp8 AOT not in vendor matrix)
        [(64, 64), (128, 128), (256, 256), (192, 128)],  # fa2_head_dim_
        [],                               # fa3_head_dim_ (sm90 dead on this stack)
        [False, True],                    # use_sliding_window_
        [False, True],                    # use_logits_soft_cap_
        False,                            # has_sm90
        False,                            # has_sm100
        False,                            # add_gemma
    )
    names = [s.name for s in specs]
    print(f"Total specs: {len(specs)}", flush=True)

    def group_of(name: str) -> str:
        if name.startswith("batch_decode_with"):
            return "decode"
        if name.startswith("batch_prefill_with"):
            return "prefill"
        if name.startswith("batch_mla_attention"):
            return "mla"
        return "functional"

    groups = {}
    for s in specs:
        groups.setdefault(group_of(s.name), []).append(s)

    # Build order: fast functional modules first, attention farm last.
    order = ["functional", "mla", "decode", "prefill"]
    ok, failed = [], []
    t_start = time.time()
    for gname in order:
        gspecs = groups.get(gname, [])
        if not gspecs:
            continue
        print(f"\n=== GROUP {gname}: {len(gspecs)} specs ==", flush=True)
        t0 = time.time()
        try:
            build_jit_specs(gspecs, verbose=False, skip_prebuilt=False)
            for s in gspecs:
                copy_one(s.name, out_dir)
                ok.append(s.name)
            print(f"GROUP {gname}: OK ({time.time()-t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"GROUP {gname}: batch build failed, falling back per-spec:",
                  str(e)[:500], flush=True)
            for s in gspecs:
                try:
                    build_jit_specs([s], verbose=False, skip_prebuilt=False)
                    copy_one(s.name, out_dir)
                    ok.append(s.name)
                    print(f"  SPEC {s.name}: OK", flush=True)
                except Exception as e2:
                    failed.append((s.name, str(e2)[:300]))
                    print(f"  SPEC {s.name}: FAILED", flush=True)
                    traceback.print_exc()

    print("\n==== SUMMARY ====", flush=True)
    print(f"OK: {len(ok)}  FAILED: {len(failed)}  elapsed: {time.time()-t_start:.0f}s",
          flush=True)
    for name, err in failed:
        print(f"FAILED {name}: {err}", flush=True)
    with open(out_dir.parent / "aot_build_result.txt", "w") as f:
        f.write(f"ok={len(ok)} failed={len(failed)}\n")
        for name, _ in failed:
            f.write(f"FAILED {name}\n")
    print("ALLDONE", flush=True)
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
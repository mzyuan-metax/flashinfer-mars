"""tvm-ffi FFI chain verification for flashinfer-mars.

The port replaces torch.utils.cpp_extension pybind FFI with tvm-ffi:
AOT/JIT artifacts are loaded via ``tvm_ffi.load_module`` and torch tensors
cross the boundary through DLPack. These cases verify the chain:

  ffi_import        - tvm_ffi imports and reports a version.
  ffi_device_hpcc   - first-class hpcc device type: Device('hpcc', 0) and
                      DLDeviceType.kDLHPCC enumerate correctly.
  ffi_load_module   - load an AOT .so through tvm_ffi.load_module (the exact
                      production loader used by flashinfer.jit.core) and check
                      the expected function symbols are exposed.
  ffi_call_roundtrip- call an AOT function (silu_and_mul) with torch tensors:
                      torch -> DLPack -> tvm-ffi -> htcc kernel -> torch,
                      checked against the fp32 torch reference.
  ffi_dlpack        - DLPack exchange: torch tensor -> tvm_ffi (via a kernel
                      call) and back, values preserved.

Single-case mode (spawned by run_suite.py):
    python test_tvm_ffi.py --case <case_id>
Prints one line:  RESULT <case_id> PASS|FAIL|SKIP <notes>
"""

import argparse
import pathlib
import sys


def _aot_so(name):
    from flashinfer.jit import env as jit_env

    return pathlib.Path(jit_env.FLASHINFER_AOT_DIR) / name / f"{name}.so"


def case_import():
    import tvm_ffi

    v = getattr(tvm_ffi, "__version__", None)
    if v is None:
        return "FAIL", "tvm_ffi has no __version__"
    return "PASS", f"tvm_ffi {v}"


def case_device_hpcc():
    import tvm_ffi

    d = tvm_ffi.Device("hpcc", 0)
    kt = tvm_ffi.DLDeviceType.kDLHPCC
    if int(kt) < 0:
        return "FAIL", "kDLHPCC enum invalid"
    # device string round-trip
    s = str(d)
    ok = "hpcc" in s.lower()
    return ("PASS" if ok else "FAIL"), f"Device('hpcc',0)={s} kDLHPCC={int(kt)}"


def case_load_module():
    import tvm_ffi

    so = _aot_so("silu_and_mul")
    if not so.exists():
        return "FAIL", f"AOT module missing: {so}"
    # Production contract: the flashinfer loader (JitSpec.build_and_load)
    # preloads the HPCC cu-bridge runtime before tvm_ffi.load_module, so the
    # cu-bridge device-host symbols referenced by the artifact resolve.
    from flashinfer.jit import core as fi_core

    fi_core._preload_cu_bridge_runtime()
    mod = tvm_ffi.load_module(str(so))
    # production API surface used by flashinfer.activation
    fns = [n for n in ("silu_and_mul",) if hasattr(mod, n)]
    # tvm-ffi modules expose functions as attributes; fall back to dir scan
    if not fns:
        names = [n for n in dir(mod) if not n.startswith("_")]
        fns = [n for n in names if "silu" in n.lower()]
    ok = bool(fns)
    return ("PASS" if ok else "FAIL"), f"loaded {so.name} symbols={fns[:4]}"


def case_call_roundtrip():
    import torch
    import torch.nn.functional as F

    import flashinfer  # goes through tvm_ffi.load_module internally

    torch.manual_seed(0)
    x = (torch.randn(8, 32) * 0.5).to(torch.float16).to("cuda").contiguous()
    got = flashinfer.silu_and_mul(x)
    torch.cuda.synchronize()
    ref = F.silu(x[:, :16].float()) * x[:, 16:].float()
    md = float((got.float() - ref).abs().max())
    ok = md <= 2e-2 and bool(got.isfinite().all()) and got.shape == (8, 16)
    return ("PASS" if ok else "FAIL"), f"silu_and_mul via tvm-ffi max_diff={md:.3g}"


def case_dlpack():
    import torch
    import torch.nn.functional as F

    import tvm_ffi

    # DLPack exchange through a real kernel call: torch tensor in, torch
    # tensor out (flashinfer.silu_and_mul accepts/returns torch tensors;
    # the tvm-ffi boundary uses DLPack under the hood).
    torch.manual_seed(1)
    x = (torch.randn(4, 16) * 0.5).to(torch.bfloat16).to("cuda").contiguous()
    got = flashinfer_mod_call(x)
    torch.cuda.synchronize()
    ref = F.silu(x[:, :8].float()) * x[:, 8:].float()
    md = float((got.float() - ref).abs().max())
    ok = md <= 3e-2 and bool(got.isfinite().all())
    return ("PASS" if ok else "FAIL"), f"bf16 DLPack roundtrip max_diff={md:.3g}"


def flashinfer_mod_call(x):
    import flashinfer

    return flashinfer.silu_and_mul(x)


CASES = {
    "ffi_import": case_import,
    "ffi_device_hpcc": case_device_hpcc,
    "ffi_load_module": case_load_module,
    "ffi_call_roundtrip": case_call_roundtrip,
    "ffi_dlpack": case_dlpack,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    args = ap.parse_args()
    cid = args.case
    if cid not in CASES:
        print(f"RESULT {cid} ERROR unknown-case")
        sys.exit(2)
    try:
        status, note = CASES[cid]()
    except Exception as e:  # noqa: BLE001
        msg = str(e).replace(chr(10), " ")[:200]
        print(f"RESULT {cid} ERROR {msg}")
        sys.exit(1)
    print(f"RESULT {cid} {status} {note}")
    sys.exit(0 if status in ("PASS", "SKIP") else 1)


if __name__ == "__main__":
    main()

"""AOT fatbin multi-architecture verification for flashinfer-mars.

Covers the AOT precompiled kernel matrix (flashinfer/data/aot):
  aot_inventory     - enumerate the AOT module matrix; assert the full
                      matrix (79 modules: 32 batch_prefill + 32 batch_decode
                      + 2 batch_mla + 13 functional) is present in the
                      installed package.
  aot_arch_markers  - binary-scan sample modules for htcore1000 / htcore1500 /
                      htcore1600 fatbin markers (multi-architecture AOT fatbin;
                      the runtime selects the marker matching the current
                      device architecture).
  aot_load_run      - production load path (JitSpec.build_and_load ->
                      tvm_ffi.load_module) on AOT-backed ops; execute on the
                      current device and check numerics (proves the current
                      arch fatbin loads and runs).
  aot_jit_fallback  - CONDITIONAL: env FI_TEST_JIT=1 forces the JIT path by
                      redirecting FLASHINFER_AOT_DIR to an empty dir, then
                      compile -> load -> run a small op end-to-end (full JIT
                      chain: htcc compile + tvm-ffi load). Default: SKIP
                      (keeps the suite fast; JIT compile takes minutes).

Single-case mode (spawned by run_suite.py for trap isolation):
    python test_aot_fatbin.py --case <case_id>
Prints one line:  RESULT <case_id> PASS|FAIL|SKIP <notes>
"""

import argparse
import os
import pathlib
import re
import sys

ARCH_MARKERS = [b"htcore1000", b"htcore1500", b"htcore1600"]
EXPECTED_MATRIX = 79  # 32 prefill + 32 decode + 2 mla + 13 functional


def _aot_dir():
    from flashinfer.jit import env as jit_env

    return pathlib.Path(jit_env.FLASHINFER_AOT_DIR)


def case_inventory():
    aot = _aot_dir()
    if not aot.is_dir():
        return "FAIL", f"AOT dir missing: {aot}"
    sos = sorted(aot.rglob("*.so"))
    names = [p.parent.name for p in sos]
    n_pre = sum(1 for n in names if n.startswith("batch_prefill"))
    n_dec = sum(1 for n in names if n.startswith("batch_decode"))
    n_mla = sum(1 for n in names if n.startswith("batch_mla"))
    n_fun = len(names) - n_pre - n_dec - n_mla
    ok = len(sos) >= EXPECTED_MATRIX and n_pre >= 32 and n_dec >= 32 and n_mla >= 2
    note = (
        f"total={len(sos)} prefill={n_pre} decode={n_dec} mla={n_mla} functional={n_fun}"
    )
    return ("PASS" if ok else "FAIL"), note


def _sample_modules():
    """Pick representative modules: one per AOT group."""
    aot = _aot_dir()
    picks = []
    for pat in ("page", "silu_and_mul", "sampling", "norm", "rope",
                "batch_decode_*", "batch_prefill_*", "batch_mla_*"):
        hits = sorted(aot.rglob(f"{pat}/*.so")) if "*" in pat else None
        if hits is None:
            d = aot / pat
            if (d / f"{pat}.so").exists():
                hits = [d / f"{pat}.so"]
        if hits:
            picks.append(hits[0])
    return picks


def case_arch_markers():
    picks = _sample_modules()
    if not picks:
        return "FAIL", "no AOT modules found"
    missing = []
    for so in picks:
        data = so.read_bytes()
        for m in ARCH_MARKERS:
            if m not in data:
                missing.append(f"{so.parent.name}:{m.decode()}")
    ok = not missing
    note = f"sampled={len(picks)} arch_markers={'1000/1500/1600' if ok else 'MISSING ' + ','.join(missing[:6])}"
    return ("PASS" if ok else "FAIL"), note


def case_load_run():
    import torch

    import flashinfer

    # AOT-backed op through the production path (AOT .so exists -> no JIT).
    torch.manual_seed(0)
    x = (torch.randn(8, 32) * 0.5).to(torch.float16).to("cuda").contiguous()
    got = flashinfer.silu_and_mul(x)
    torch.cuda.synchronize()
    import torch.nn.functional as F

    ref = F.silu(x[:, :16].float()) * x[:, 16:].float()
    md = float((got.float() - ref).abs().max())
    ok = md <= 2e-2 and bool(got.isfinite().all())
    # second AOT-backed op: rope (different source module)
    nnz, HS = 16, 128
    q = (torch.randn(nnz, 8 * HS) * 0.5).to(torch.float16).to("cuda").contiguous()
    k = (torch.randn(nnz, 8 * HS) * 0.5).to(torch.float16).to("cuda").contiguous()
    pos = torch.arange(nnz, device="cuda")
    cos = torch.randn(nnz, HS // 2) * 0.2 + 1.0
    sin = torch.randn(nnz, HS // 2) * 0.3
    cache = torch.cat([cos, sin], -1).to(torch.float32).to("cuda")
    qo, ko = flashinfer.apply_rope_with_cos_sin_cache(pos, q, k, HS, cache, is_neox=True)
    torch.cuda.synchronize()
    ok2 = bool(qo.isfinite().all() and ko.isfinite().all())
    note = f"silu max_diff={md:.3g} rope finite={ok2}"
    return ("PASS" if (ok and ok2) else "FAIL"), note


def case_jit_fallback():
    if os.environ.get("FI_TEST_JIT", "0") != "1":
        return "SKIP", "set FI_TEST_JIT=1 to run the JIT compile->load->run chain (heavy)"
    import pathlib
    import tempfile

    import torch

    from flashinfer.jit import env as jit_env

    import flashinfer

    # Redirect the AOT dir to an empty temp dir so build_and_load() falls
    # through to the JIT path (ninja/htcc compile -> tvm_ffi.load_module).
    with tempfile.TemporaryDirectory() as td:
        empty = pathlib.Path(td) / "no-aot"
        empty.mkdir()
        orig = jit_env.FLASHINFER_AOT_DIR
        jit_env.FLASHINFER_AOT_DIR = empty
        try:
            torch.manual_seed(0)
            x = (torch.randn(8, 32) * 0.5).to(torch.float16).to("cuda").contiguous()
            got = flashinfer.silu_and_mul(x)  # triggers JIT compile (cached after first run)
            torch.cuda.synchronize()
            import torch.nn.functional as F

            ref = F.silu(x[:, :16].float()) * x[:, 16:].float()
            md = float((got.float() - ref).abs().max())
            ok = md <= 2e-2 and bool(got.isfinite().all())
            # JIT artifact must exist under the JIT cache dir
            jit_so = jit_env.FLASHINFER_JIT_DIR / "silu_and_mul" / "silu_and_mul.so"
            note = f"jit max_diff={md:.3g} artifact={jit_so.exists()}"
            return ("PASS" if (ok and jit_so.exists()) else "FAIL"), note
        finally:
            jit_env.FLASHINFER_AOT_DIR = orig


CASES = {
    "aot_inventory": case_inventory,
    "aot_arch_markers": case_arch_markers,
    "aot_load_run": case_load_run,
    "aot_jit_fallback": case_jit_fallback,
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

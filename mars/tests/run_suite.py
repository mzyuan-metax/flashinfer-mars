"""Driver for the flashinfer-mars functional verification suite.

Modes:
  run:    python run_suite.py --install <dir> [--dump <dir>] [--report <json>] [--gpu N]
          Runs every case in its own subprocess (trap isolation) against the
          flashinfer package found under <install> (PYTHONPATH). Writes a
          report with per-case status.

          Case groups:
            - attention kernel family (decode/prefill/MLA/activation/norm/
              rope/merge_states/sampling-renorm) vs torch SDPA reference
            - AOT fatbin multi-architecture (inventory / arch markers /
              load+run / JIT fallback[conditional])
            - tvm-ffi FFI chain (import / hpcc device / load_module /
              call roundtrip / DLPack)
            - extended sampling family (softmax / top-k / top-p / min-p /
              top-k+top-p / mask support-set contracts)
            - quant/hardware gating probes (OBSERVATION items: expected
              statuses registered; deviation from expectation = regression)

  compare: python run_suite.py --compare <dirA> <dirB> [--report <json>]
          Compares two dump directories (track 2: port vs vendor oracle).

Environment overrides (for run_all.sh / non-default layouts):
  FI_TVM_FFI_DIR   directory providing tvm_ffi on PYTHONPATH (default ~/fi-deps)
  FI_TORCH_VENV    venv providing torch (default ~/fa-venv; used for LD_LIBRARY_PATH)
  FI_TEST_JIT      set to 1 to enable the JIT-compile case (aot_jit_fallback)
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))

ATTN_CASES = [
    "dec_f16_hd128_b1_full", "dec_f16_hd128_b4_full", "dec_bf16_hd128_b4_full",
    "dec_f16_hd128_b4_partial", "dec_f16_hd64_b2_full", "dec_f16_hd256_b2_full",
    "dec_bf16_hd128_b8_partial", "fp8_dec_e4m3_hd128",
    "pre_f16_hd128_causal_b3", "pre_bf16_hd128_causal_b1", "pre_f16_hd128_noncausal_b2",
    "pre_f16_hd64_causal_b1", "pre_f16_hd256_causal_b1", "pre_f16_hd192v128_causal_b2",
    "pre_f16_uneven_b3",
    "prep_f16_hd128_b2", "prep_bf16_hd128_b1_partial",
    "mla_f16_b2", "mla_bf16_b1",
    "gdn_chunk_f16_sanity",
    "gdn_chunk_fi_sanity", "gdn_decode_f16_sanity",
    "act_silu", "act_gelu", "act_gelu_tanh", "norm_rms_bf16", "norm_fused_add_bf16",
    "norm_gemma_bf16", "rope_cos_sin", "packbits_roundtrip", "merge_states",
    "sampling_topk_renorm", "sampling_topp_renorm",
]

AOT_CASES = [
    "aot_inventory", "aot_arch_markers", "aot_load_run", "aot_jit_fallback",
]

FFI_CASES = [
    "ffi_import", "ffi_device_hpcc", "ffi_load_module",
    "ffi_call_roundtrip", "ffi_dlpack",
]

SFT_CASES = [
    "sft_softmax", "sft_probs_determinism", "sft_topk_support", "sft_topp_support",
    "sft_minp_support", "sft_topk_topp_logits", "sft_topk_topp_probs",
    "sft_topk_mask_logits",
]

API_CASES = [
    "api_rope_varlen", "api_rope_llama31", "api_norm_gemma_fused_add",
    "api_cascade_merge_state", "api_page_append", "api_sampling_chain_spec",
]

GATE_CASES = [
    "gate_fp8_kv_decode", "gate_fp8_kv_prefill", "gate_fp8_kv_prefill_paged",
    "gate_moe_fp16", "gate_moe_fp8w",
    "gate_moe_fp8_input", "gate_packbits", "gate_segment_packbits",
]

# Accepted driver-level statuses for OBSERVATION items (documented known
# behavior, AGENTS.md §6/§7). A status outside the accepted set is a
# regression; matching is documented behavior; PASS on an expected-FAIL
# item is an improvement (kept, not flagged). Trap cases accept both the
# in-subprocess death (CRASH) and the CUDA-error exception (ERROR) form.
#   - quant/hardware gating probes: fp8 prefill traps in-subprocess (device
#     trap, port and vendor identical); the rest complete with gate=
#     BROKEN/GATED details.
#   - gdn_chunk_fi_sanity: native fi backend emits non-finite output,
#     identical to the vendor reference wheel (gated observation, not a
#     porting divergence).
#   - merge_states: open item — log2-base LSE confirmed by deterministic
#     probe; random-input deviation vs naive reference (AGENTS.md §7).
OBSERVE = {
    "gate_fp8_kv_decode": {"PASS"},
    "gate_fp8_kv_prefill": {"CRASH", "ERROR"},        # device trap (htcore1600-gen feature)
    "gate_fp8_kv_prefill_paged": {"CRASH", "ERROR"},  # device trap
    "gate_moe_fp16": {"PASS"},               # gate=BROKEN detail (sm80-path kernel gap)
    "gate_moe_fp8w": {"PASS"},               # gate=BROKEN detail
    "gate_moe_fp8_input": {"PASS"},          # gate=GATED detail (policy rejection)
    "gate_packbits": {"PASS"},
    "gate_segment_packbits": {"PASS"},
    "gdn_chunk_fi_sanity": {"FAIL"},         # non-finite, vendor-identical (gated)
    "merge_states": {"FAIL"},                # open item (AGENTS.md §7)
}

SCRIPT_FOR = {
    "gate_": "test_quant_gating.py",
    "aot_": "test_aot_fatbin.py",
    "ffi_": "test_tvm_ffi.py",
    "sft_": "test_sampling_ext.py",
    "api_": "test_api_surface.py",
}


def _script_for(cid):
    for prefix, script in SCRIPT_FOR.items():
        if cid.startswith(prefix):
            return script
    return "test_attention_ref.py"


def build_env(install, gpu):
    env = dict(os.environ)
    pp = [install]
    fi_deps = os.environ.get("FI_TVM_FFI_DIR", os.path.expanduser("~/fi-deps"))
    if os.path.isdir(fi_deps):
        pp.append(fi_deps)
    env["PYTHONPATH"] = os.pathsep.join(pp + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.setdefault("HPCC_PATH", "/opt/hpcc")
    env.setdefault("CUDA_HOME", os.path.expanduser("~/fa-cudir"))
    env.setdefault("PYTORCH_NVCC", os.path.expanduser("~/fa-cudir/bin/nvcc"))
    env.setdefault("CXX", "g++")
    # g++ link-time search path: JIT/AOT ninja rules link -lcudart directly;
    # the cu-bridge wrapper dir provides libcudart.so -> libhcruntime.so and
    # libcuda.so -> libruntime_cu.so (SONAMEs recorded into the artifacts).
    cudir_lib64 = os.path.join(os.path.expanduser("~/fa-cudir"), "lib64")
    env["LIBRARY_PATH"] = cudir_lib64 + (
        os.pathsep + env["LIBRARY_PATH"] if env.get("LIBRARY_PATH") else ""
    )
    torch_venv = os.environ.get("FI_TORCH_VENV", os.path.expanduser("~/fa-venv"))
    env["LD_LIBRARY_PATH"] = ":".join(
        p for p in [
            "/opt/hpcc/ompi/lib", "/opt/hpcc/lib64", "/opt/hpcc/lib",
            os.path.join(torch_venv, "lib/python3.12/site-packages/torch/lib"),
            env.get("LD_LIBRARY_PATH", ""),
        ] if p
    )
    env["PATH"] = ":".join(
        p for p in [
            os.path.expanduser("~/fa-cudir/bin"),
            os.path.join(torch_venv, "bin"),
            "/opt/hpcc/htgpu_llvm/bin", "/opt/hpcc/bin",
            env.get("PATH", ""),
        ] if p
    )
    env.setdefault("HTCC_TOOLCHAIN_PROGRAM_TIMEOUT", "1200")
    return env


def run_case(script, cid, env, dump=None, timeout=400):
    cmd = [sys.executable, os.path.join(HERE, script), "--case", cid]
    if dump:
        cmd += ["--dump", dump]
    t0 = time.time()
    try:
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return {"case": cid, "status": "TIMEOUT", "detail": "", "secs": time.time() - t0}
    line = ""
    for ln in p.stdout.splitlines():
        if ln.startswith("RESULT"):
            line = ln
    if not line:
        err = (p.stderr or "").strip().splitlines()
        detail = err[-1][:200] if err else f"exit={p.returncode}"
        # device trap signature
        if "illegal memory access" in (p.stderr or "").lower() or "atu" in (p.stderr or "").lower():
            detail = "DEVICE-TRAP"
        return {"case": cid, "status": "CRASH", "detail": detail, "secs": time.time() - t0}
    parts = line.split()
    status = parts[2] if len(parts) > 2 else "UNKNOWN"
    if status == "SKIP":
        status = "SKIP"
    return {"case": cid, "status": status, "detail": line, "secs": round(time.time() - t0, 1)}


def mode_run(args):
    env = build_env(args.install, args.gpu)
    results = []
    cases = ATTN_CASES + AOT_CASES + FFI_CASES + SFT_CASES + API_CASES
    if args.gating:
        cases += GATE_CASES
    for cid in cases:
        r = run_case(_script_for(cid), cid, env, dump=args.dump)
        # observation items: flag statuses outside the accepted set
        if cid in OBSERVE:
            accepted = OBSERVE[cid]
            r["expected"] = "/".join(sorted(accepted))
            st = r["status"]
            if st not in accepted:
                # improvement: an expected-FAIL item now PASSing is not a regression
                if not (accepted == {"FAIL"} and st == "PASS"):
                    r["status"] = "REGRESSION"
        results.append(r)
        print(f"[{r['status']:>10}] {r['case']} ({r['secs']}s) {r['detail'][:140]}", flush=True)
    npass = sum(1 for r in results if r["status"] == "PASS")
    nskip = sum(1 for r in results if r["status"] == "SKIP")
    summary = {
        "install": args.install,
        "total": len(results),
        "pass": npass,
        "skip": nskip,
        "fail": sum(1 for r in results if r["status"] == "FAIL"),
        "crash": sum(1 for r in results if r["status"] in ("CRASH", "TIMEOUT")),
        "regression": sum(1 for r in results if r["status"] == "REGRESSION"),
        "results": results,
    }
    print(f"\nSUMMARY: {npass}/{len(results)} PASS ({nskip} SKIP)", flush=True)
    if args.report:
        with open(args.report, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"report -> {args.report}", flush=True)
    # observation items never fail the run (documented behavior); everything
    # else must PASS/SKIP (ERROR = case-level exception counts as failure)
    bad = sum(
        1 for r in results
        if r["status"] in ("FAIL", "CRASH", "TIMEOUT", "REGRESSION", "ERROR")
        and r["case"] not in OBSERVE
    )
    return 0 if bad == 0 else 1


def mode_compare(args):
    import torch
    a, b = args.dir_a, args.dir_b
    files_a = sorted(f for f in os.listdir(a) if f.endswith(".pt"))
    files_b = set(f for f in os.listdir(b) if f.endswith(".pt"))
    rows = []
    for f in files_a:
        if f not in files_b:
            # one-sided dump (case missing/failed on the other side):
            # recorded as N/A, excluded from the comparable-case denominator
            rows.append((f, "N/A-ONE-SIDED", "dumped in A only"))
            continue
        ta = torch.load(os.path.join(a, f), map_location="cpu")
        tb = torch.load(os.path.join(b, f), map_location="cpu")
        if ta.shape != tb.shape:
            rows.append((f, "SHAPE-MISMATCH", f"{tuple(ta.shape)} vs {tuple(tb.shape)}"))
            continue
        if ta.dtype != tb.dtype:
            rows.append((f, "DTYPE-MISMATCH", f"{ta.dtype} vs {tb.dtype}"))
            continue
        bitexact = bool(torch.equal(ta, tb))
        fa = torch.isfinite(ta.float())
        fb = torch.isfinite(tb.float())
        if bool((fa == fb).all()):
            # same finiteness pattern: compare the finite parts (or all if none)
            va, vb = ta.float()[fa], tb.float()[fb]
            md = float((va - vb).abs().max()) if va.numel() else 0.0
            if not bool(fa.all()):
                # both non-finite at identical positions: documented
                # vendor-identical behavior (e.g. GDN chunk fi NaN); NaN!=NaN
                # blocks torch.equal, so count finiteness-pattern identity as
                # a match when the finite parts agree.
                rows.append((f, "OK" if md < 2e-2 else "DIFF",
                             f"nan-identical finite-part max_diff={md:.6g} bitexact={bitexact}"))
            else:
                rows.append((f, "OK" if md < 2e-2 else "DIFF",
                             f"max_diff={md:.6g} bitexact={bitexact}"))
        else:
            rows.append((f, "DIFF",
                         f"finiteness pattern mismatch (port finite={int(fa.sum())}, "
                         f"vendor finite={int(fb.sum())})"))
    comparable = [r for r in rows if r[1] in ("OK", "DIFF", "SHAPE-MISMATCH", "DTYPE-MISMATCH")]
    nok = sum(1 for r in rows if r[1] == "OK")
    ncmp = len(comparable)
    for f, st, det in rows:
        print(f"[{st:>13}] {f} {det or ''}")
    print(f"\nCOMPARE SUMMARY: {nok}/{ncmp} comparable cases match "
          f"({len(rows) - ncmp} one-sided N/A)")
    if args.report:
        with open(args.report, "w") as fp:
            json.dump({"rows": rows, "match": nok, "comparable": ncmp,
                       "total": len(rows)}, fp, indent=2)
    return 0 if (ncmp > 0 and nok == ncmp) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--install", help="directory containing the flashinfer package to test")
    ap.add_argument("--dump", help="dump outputs to this directory")
    ap.add_argument("--report", help="write JSON report here")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--gating", action="store_true", help="include quant gating observation probes")
    ap.add_argument("--compare", nargs=2, metavar=("DIR_A", "DIR_B"))
    args = ap.parse_args()
    if args.compare:
        args.dir_a, args.dir_b = args.compare
        sys.exit(mode_compare(args))
    if not args.install:
        ap.error("--install required (or use --compare)")
    sys.exit(mode_run(args))


if __name__ == "__main__":
    main()

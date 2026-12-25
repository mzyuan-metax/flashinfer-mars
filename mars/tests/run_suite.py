"""Driver for the flashinfer-mars dual-track verification suite.

Modes:
  run:    python run_suite.py --install <dir> [--dump <dir>] [--report <json>] [--gpu N]
          Runs every case in its own subprocess (trap isolation) against the
          flashinfer package found under <install> (PYTHONPATH). Writes a
          report with per-case status.
  compare: python run_suite.py --compare <dirA> <dirB> [--report <json>]
          Compares two dump directories (track 2: port vs vendor oracle).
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

GATE_CASES = [
    "gate_fp8_kv_decode", "gate_fp8_kv_prefill", "gate_fp8_kv_prefill_paged",
    "gate_moe_fp16", "gate_moe_fp8w",
    "gate_moe_fp8_input", "gate_packbits", "gate_segment_packbits",
]


def build_env(install, gpu):
    env = dict(os.environ)
    pp = [install]
    fi_deps = os.path.expanduser("~/fi-deps")
    if os.path.isdir(fi_deps):
        pp.append(fi_deps)
    env["PYTHONPATH"] = os.pathsep.join(pp + [env.get("PYTHONPATH", "")]).strip(os.pathsep)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.setdefault("HPCC_PATH", "/opt/hpcc")
    env.setdefault("CUDA_HOME", os.path.expanduser("~/fa-cudir"))
    env.setdefault("PYTORCH_NVCC", os.path.expanduser("~/fa-cudir/bin/nvcc"))
    env.setdefault("CXX", "g++")
    env["LD_LIBRARY_PATH"] = ":".join(
        p for p in [
            "/opt/hpcc/ompi/lib", "/opt/hpcc/lib64", "/opt/hpcc/lib",
            os.path.expanduser("~/fa-venv/lib/python3.12/site-packages/torch/lib"),
            env.get("LD_LIBRARY_PATH", ""),
        ] if p
    )
    env["PATH"] = ":".join(
        p for p in [
            os.path.expanduser("~/fa-cudir/bin"),
            os.path.expanduser("~/fa-venv/bin"),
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
    cases = ATTN_CASES + (GATE_CASES if args.gating else [])
    for cid in cases:
        script = "test_quant_gating.py" if cid.startswith("gate_") else "test_attention_ref.py"
        r = run_case(script, cid, env, dump=args.dump)
        results.append(r)
        print(f"[{r['status']:>7}] {r['case']} ({r['secs']}s) {r['detail'][:140]}", flush=True)
    npass = sum(1 for r in results if r["status"] == "PASS")
    nskip = sum(1 for r in results if r["status"] == "SKIP")
    summary = {
        "install": args.install,
        "total": len(results),
        "pass": npass,
        "skip": nskip,
        "fail": sum(1 for r in results if r["status"] == "FAIL"),
        "crash": sum(1 for r in results if r["status"] in ("CRASH", "TIMEOUT")),
        "results": results,
    }
    print(f"\nSUMMARY: {npass}/{len(results)} PASS ({nskip} SKIP)", flush=True)
    if args.report:
        with open(args.report, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"report -> {args.report}", flush=True)
    bad = sum(1 for r in results if r["status"] in ("FAIL", "CRASH", "TIMEOUT"))
    return 0 if bad == 0 else 1


def mode_compare(args):
    import torch
    a, b = args.dir_a, args.dir_b
    files_a = sorted(f for f in os.listdir(a) if f.endswith(".pt"))
    files_b = set(f for f in os.listdir(b) if f.endswith(".pt"))
    rows = []
    for f in files_a:
        if f not in files_b:
            rows.append((f, "MISSING-IN-B", None))
            continue
        ta = torch.load(os.path.join(a, f), map_location="cpu")
        tb = torch.load(os.path.join(b, f), map_location="cpu")
        if ta.shape != tb.shape:
            rows.append((f, "SHAPE-MISMATCH", f"{tuple(ta.shape)} vs {tuple(tb.shape)}"))
            continue
        if ta.dtype != tb.dtype:
            rows.append((f, "DTYPE-MISMATCH", f"{ta.dtype} vs {tb.dtype}"))
            continue
        d = (ta.float() - tb.float()).abs()
        md = float(d.max())
        bitexact = bool(torch.equal(ta, tb))
        rows.append((f, "OK" if md < 2e-2 else "DIFF", f"max_diff={md:.6g} bitexact={bitexact}"))
    nok = sum(1 for r in rows if r[1] == "OK")
    for f, st, det in rows:
        print(f"[{st:>13}] {f} {det or ''}")
    print(f"\nCOMPARE SUMMARY: {nok}/{len(rows)} match")
    if args.report:
        with open(args.report, "w") as fp:
            json.dump({"rows": rows, "match": nok, "total": len(rows)}, fp, indent=2)
    return 0 if nok == len(rows) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--install", help="directory containing the flashinfer package to test")
    ap.add_argument("--dump", help="dump outputs to this directory")
    ap.add_argument("--report", help="write JSON report here")
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--gating", action="store_true", help="include quant gating cases")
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

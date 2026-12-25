"""Extended sampling kernel family verification for flashinfer-mars.

The base suite (test_attention_ref.py) covers top_k/top_p renorm (deterministic
numerics). This file covers the remaining sampling family against torch
references — contract-level checks (support-set membership + determinism +
numerics), since rejection sampling is needle-driven, not deterministic per
se:

  sft_softmax            - flashinfer.softmax vs torch.softmax (numerics).
  sft_probs_determinism  - sampling_from_probs: valid category, reproducible
                           under identical uniform needles (deterministic=True).
  sft_topk_support       - top_k_sampling_from_probs: every successful sample
                           lies in the row's top-k set; reproducible.
  sft_topp_support       - top_p_sampling_from_probs: successful samples lie
                           in the cumulative-p support set (flashinfer keep
                           semantics: keep while running sum < p, first kept).
  sft_minp_support       - min_p_sampling_from_probs: successful samples
                           satisfy probs >= min_p * max(probs) (kernel pivot).
  sft_topk_topp_logits   - top_k_top_p_sampling_from_logits: successful
                           samples lie in top_k ∩ top_p support.
  sft_topk_topp_probs    - top_k_top_p_sampling_from_probs: same contract.
  sft_topk_mask_logits   - top_k_mask_logits: non-top-k entries become -inf,
                           top-k entries keep their value.

Single-case mode (spawned by run_suite.py):
    python test_sampling_ext.py --case <case_id>
Prints one line:  RESULT <case_id> PASS|FAIL|SKIP <notes>
"""

import argparse
import sys

import torch

DEV = "cuda"
B, V = 32, 64  # batch, vocab
ROUNDS = 64    # rejection-sampling rounds (generous; success rate ~1)


def _probs(seed=0):
    torch.manual_seed(seed)
    return torch.softmax(torch.randn(B, V, device=DEV), -1)


def _needles(seed=1):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return torch.rand(ROUNDS, B, generator=g, device=DEV)


def _support_topk(probs, k):
    return probs.topk(k, dim=1).indices  # [B, k]


def _support_topp(probs, p):
    srt, idx = probs.sort(dim=-1, descending=True)
    cum = srt.cumsum(-1)
    keep = (cum - srt) < p  # flashinfer keep semantics
    keep[:, 0] = True
    mask = torch.zeros_like(probs)
    mask.scatter_(1, idx, keep.to(mask.dtype))
    return mask.bool()  # [B, V] support mask


def case_softmax():
    import flashinfer

    torch.manual_seed(0)
    logits = torch.randn(B, V, device=DEV)
    temp = 0.7
    got = flashinfer.softmax(logits, temp)
    torch.cuda.synchronize()
    ref = torch.softmax(logits / temp, dim=-1)
    md = float((got.float() - ref).abs().max())
    ok = md <= 1e-5 and bool(got.isfinite().all())
    return ("PASS" if ok else "FAIL"), f"softmax max_diff={md:.3g}"


def case_probs_determinism():
    import flashinfer

    probs = _probs(0)
    # sampling_from_probs takes 1-D needles [batch] (no rejection rounds)
    g = torch.Generator(device=DEV).manual_seed(1)
    needles = torch.rand(B, generator=g, device=DEV)
    s1 = flashinfer.sampling_from_probs(probs.clone(), needles.clone())
    s2 = flashinfer.sampling_from_probs(probs.clone(), needles.clone())
    torch.cuda.synchronize()
    valid = bool(((s1 >= 0) & (s1 < V)).all())
    same = bool(torch.equal(s1, s2))
    ok = valid and same
    return ("PASS" if ok else "FAIL"), f"valid={valid} deterministic={same}"


def case_topk_support():
    import flashinfer

    k = 10
    probs = _probs(0)
    needles = _needles(1)
    s, ok_flag = flashinfer.top_k_sampling_from_probs(probs.clone(), needles.clone(), k)
    s2, _ = flashinfer.top_k_sampling_from_probs(probs.clone(), needles.clone(), k)
    torch.cuda.synchronize()
    succ = ok_flag.bool()
    support = _support_topk(probs, k)  # [B, k]
    in_support = (support == s.unsqueeze(1)).any(dim=1)
    viol = int((succ & ~in_support).sum())
    repro = bool(torch.equal(s[succ], s2[succ])) if succ.any() else True
    ok = viol == 0 and repro and float(succ.float().mean()) >= 0.9
    return ("PASS" if ok else "FAIL"), f"success={float(succ.float().mean()):.2f} viol={viol} repro={repro}"


def case_topp_support():
    import flashinfer

    p = 0.9
    probs = _probs(0)
    needles = _needles(1)
    s, ok_flag = flashinfer.top_p_sampling_from_probs(probs.clone(), needles.clone(), p)
    torch.cuda.synchronize()
    succ = ok_flag.bool()
    support = _support_topp(probs, p)  # [B, V]
    in_support = support.gather(1, s.unsqueeze(1)).squeeze(1)
    viol = int((succ & ~in_support).sum())
    ok = viol == 0 and float(succ.float().mean()) >= 0.9
    return ("PASS" if ok else "FAIL"), f"success={float(succ.float().mean()):.2f} viol={viol}"


def case_minp_support():
    import flashinfer

    min_p = 0.05
    probs = _probs(0)
    needles = _needles(1)
    s = flashinfer.min_p_sampling_from_probs(probs.clone(), needles.clone(), min_p)
    torch.cuda.synchronize()
    pivot = probs.max(dim=1, keepdim=True).values * min_p  # kernel pivot semantics
    keep = probs >= pivot
    in_support = keep.gather(1, s.unsqueeze(1)).squeeze(1)
    viol = int((~in_support).sum())
    ok = viol == 0
    return ("PASS" if ok else "FAIL"), f"viol={viol} (support=probs>={min_p}*max)"


def case_topk_topp_logits():
    import flashinfer

    k, p = 10, 0.9
    torch.manual_seed(0)
    logits = torch.randn(B, V, device=DEV) * 2.0
    needles = _needles(1)
    s, ok_flag = flashinfer.top_k_top_p_sampling_from_logits(
        logits.clone(), needles.clone(), k, p
    )
    torch.cuda.synchronize()
    succ = ok_flag.bool()
    support = _support_topk(probs_from_logits(logits), k)
    in_topk = (support == s.unsqueeze(1)).any(dim=1)
    support_p = _support_topp(probs_from_logits(logits), p)
    in_topp = support_p.gather(1, s.unsqueeze(1)).squeeze(1)
    viol = int((succ & ~(in_topk & in_topp)).sum())
    ok = viol == 0 and float(succ.float().mean()) >= 0.9
    return ("PASS" if ok else "FAIL"), f"success={float(succ.float().mean()):.2f} viol={viol}"


def case_topk_topp_probs():
    import flashinfer

    k, p = 10, 0.9
    probs = _probs(0)
    needles = _needles(1)
    s, ok_flag = flashinfer.top_k_top_p_sampling_from_probs(
        probs.clone(), needles.clone(), k, p
    )
    torch.cuda.synchronize()
    succ = ok_flag.bool()
    support = _support_topk(probs, k)
    in_topk = (support == s.unsqueeze(1)).any(dim=1)
    support_p = _support_topp(probs, p)
    in_topp = support_p.gather(1, s.unsqueeze(1)).squeeze(1)
    viol = int((succ & ~(in_topk & in_topp)).sum())
    ok = viol == 0 and float(succ.float().mean()) >= 0.9
    return ("PASS" if ok else "FAIL"), f"success={float(succ.float().mean()):.2f} viol={viol}"


def case_topk_mask_logits():
    import flashinfer

    k = 10
    torch.manual_seed(0)
    logits = torch.randn(B, V, device=DEV) * 2.0
    masked = flashinfer.top_k_mask_logits(logits.clone(), k)
    torch.cuda.synchronize()
    support = _support_topk(logits, k)
    keep_mask = torch.zeros_like(logits, dtype=torch.bool)
    keep_mask.scatter_(1, support, True)
    kept_ok = bool((masked[keep_mask] == logits[keep_mask]).all())
    masked_vals = masked[~keep_mask]
    inf_ok = bool(torch.isinf(masked_vals).all() and (masked_vals < 0).all())
    ok = kept_ok and inf_ok
    return ("PASS" if ok else "FAIL"), f"topk_kept={kept_ok} rest_-inf={inf_ok}"


def probs_from_logits(logits):
    return torch.softmax(logits.float(), dim=-1)


CASES = {
    "sft_softmax": case_softmax,
    "sft_probs_determinism": case_probs_determinism,
    "sft_topk_support": case_topk_support,
    "sft_topp_support": case_topp_support,
    "sft_minp_support": case_minp_support,
    "sft_topk_topp_logits": case_topk_topp_logits,
    "sft_topk_topp_probs": case_topk_topp_probs,
    "sft_topk_mask_logits": case_topk_mask_logits,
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

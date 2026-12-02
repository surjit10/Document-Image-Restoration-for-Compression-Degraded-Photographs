#!/usr/bin/env python
"""Final comparison of the best exploratory configuration (scaled geometry + A2 + Sauvola 25/0.15, "D") with the frozen pipeline.

CER = PSM 11 unless stated; images a variant could not process count as the unrestored input (failure-inclusive). Intervals: 1000
bootstrap resamples of the 30 documents (seed 42). dev = even document id, test = odd (pre-registered)."""
import glob, json, sys
import numpy as np
R = "outputs/smartdoc_qa/"
def load(d, c, g):
    out = {}
    for f in glob.glob(f"{R}{d}/records/{c}/{g}/*.json"):
        try:
            r = json.load(open(f))
        except Exception:
            continue
        if not r.get("error"):
            out[r["image_id"]] = r
    return out
def val(r, v, psm="psm11", strict=False, metric="cer"):
    b = r["baseline"].get(psm, {}).get(metric)
    x = r["variants"].get(v)
    if not x or not x.get("succeeded") or psm not in x.get("ocr", {}):
        return b
    if strict and "identity_fallback" in (x["stages"].get("geometry", {}).get("warnings") or []):
        return b
    return x["ocr"][psm][metric]
def boot(delta, docs, seed=42):
    ud = np.unique(docs); pd = np.array([delta[docs == u].mean() for u in ud]); rng = np.random.default_rng(seed)
    b = [pd[rng.integers(0, len(pd), len(pd))].mean() for _ in range(1000)]
    return np.percentile(b, [2.5, 97.5])
def report(title, base, cfgs, docs, ids_note):
    print(f"\n{title}  ({ids_note})  unrestored mean = {base.mean():.3f}")
    ref = cfgs[0][1]
    for name, v in cfgs:
        d = v - base; lo, hi = boot(d, docs)
        line = f"  {name:34s} mean {v.mean():.3f}  d {d.mean():+.3f} [{lo:+.3f},{hi:+.3f}]  dev {d[docs%2==0].mean():+.3f} test {d[docs%2==1].mean():+.3f}"
        if v is not ref:
            dd = v - ref; l2, h2 = boot(dd, docs); line += f"  vs {cfgs[0][0]}: {dd.mean():+.3f} [{l2:+.3f},{h2:+.3f}]"
        print(line)
for cond in ("capture_only", "sim_whatsapp_2026"):
    fr = load("native_full/results", cond, "classical"); D = load("v2v3/explore_D", cond, "explore")
    A = load("v2v3/explore_A", cond, "explore"); V2 = load("v2v3/full_v2", cond, "classical")
    ids = sorted(i for i in D if i in fr and "A2" in D[i]["variants"])
    docs = np.array([int(fr[i]["row"]["document_id"]) for i in ids]); base = np.array([fr[i]["baseline"]["psm11"]["cer"] for i in ids])
    cfgs = [("frozen C0", np.array([val(fr[i], "C0") for i in ids])), ("frozen A2", np.array([val(fr[i], "A2") for i in ids])),
            ("scaled A2 (frozen Sauvola)", np.array([val(A[i], "A2") for i in ids if i in A]) if all(i in A for i in ids) else None),
            ("D lenient (all processed)", np.array([val(D[i], "A2") for i in ids])), ("D strict (fallback = failure)", np.array([val(D[i], "A2", strict=True) for i in ids]))]
    if cond == "sim_whatsapp_2026" and all(i in V2 for i in ids): cfgs.append(("V2 C0", np.array([val(V2[i], "C0") for i in ids])))
    cfgs = [c for c in cfgs if c[1] is not None]
    report(f"{cond} CER", base, cfgs, docs, f"n={len(ids)}")
    # WER
    basew = np.array([fr[i]["baseline"]["psm11"]["wer"] for i in ids])
    cw = [("frozen C0", np.array([val(fr[i], "C0", metric="wer") for i in ids])), ("D lenient", np.array([val(D[i], "A2", metric="wer") for i in ids]))]
    report(f"{cond} WER", basew, cw, docs, f"n={len(ids)}")
    print("  coverage: frozen C0 processed {:.1f}%, D processed {:.1f}% (strict {:.1f}%)".format(
        100*np.mean([fr[i]["variants"]["C0"]["succeeded"] for i in ids]), 100*np.mean([D[i]["variants"]["A2"]["succeeded"] for i in ids]),
        100*np.mean([D[i]["variants"]["A2"]["succeeded"] and "identity_fallback" not in (D[i]["variants"]["A2"]["stages"].get("geometry", {}).get("warnings") or []) for i in ids])))
# PSM 3 robustness
print("\n==== PSM 3 (every image) ====")
for cond in ("capture_only", "sim_whatsapp_2026"):
    Dp = load("v2v3/explore_D_psm3", cond, "explore"); Ap = load("v2v3/explore_A2_psm3", cond, "explore"); ff = load("v2v3/full_frozen", cond, "classical")
    ids = sorted(i for i in Dp if "psm3" in Dp[i]["baseline"] and "psm3" in Dp[i]["variants"].get("A2", {}).get("ocr", {}))
    if not ids: continue
    docs = np.array([int(Dp[i]["row"]["document_id"]) for i in ids]); base = np.array([Dp[i]["baseline"]["psm3"]["cer"] for i in ids])
    cfgs = []
    idf = [i for i in ids if i in ff and "psm3" in ff[i]["variants"].get("C0", {}).get("ocr", {}) or (i in ff and not ff[i]["variants"]["C0"].get("succeeded"))]
    cfgs.append(("scaled A2 + Sauvola 25 (D)", np.array([val(Dp[i], "A2", "psm3") for i in ids])))
    ida = [i for i in ids if i in Ap]
    report(f"{cond} PSM 3 CER", base, cfgs, docs, f"n={len(ids)} images")
    if ida:
        docsa = np.array([int(Dp[i]["row"]["document_id"]) for i in ida]); basea = np.array([Dp[i]["baseline"]["psm3"]["cer"] for i in ida])
        cs = [("scaled A2 (frozen Sauvola)", np.array([val(Ap[i], "A2", "psm3") for i in ida])), ("D", np.array([val(Dp[i], "A2", "psm3") for i in ida]))]
        report(f"{cond} PSM 3 CER (both runs)", basea, cs, docsa, f"n={len(ida)}")
    idc = [i for i in ids if i in ff and ff[i]["variants"].get("C0") and "psm3" in ff[i]["variants"]["C0"].get("ocr", {})]
    if idc:
        docsc = np.array([int(Dp[i]["row"]["document_id"]) for i in idc]); basec = np.array([Dp[i]["baseline"]["psm3"]["cer"] for i in idc])
        cs = [("frozen C0", np.array([val(ff[i], "C0", "psm3") for i in idc])), ("D", np.array([val(Dp[i], "A2", "psm3") for i in idc]))]
        report(f"{cond} PSM 3 CER (frozen C0 available)", basec, cs, docsc, f"n={len(idc)}")

#!/usr/bin/env python
"""Numbers and figures for the report section on the improved SmartDoc-QA variant (writes report_numbers.json and report/figures/*.pdf)."""
import csv, glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = "outputs/smartdoc_qa/"
FIG = "report/figures/"
def load(d, c, g):
    out = {}
    for f in glob.glob(f"{R}{d}/records/{c}/{g}/*.json"):
        try: r = json.load(open(f))
        except Exception: continue
        if not r.get("error"): out[r["image_id"]] = r
    return out
def val(r, v, psm="psm11", strict=False, metric="cer"):
    b = r["baseline"].get(psm, {}).get(metric); x = r["variants"].get(v)
    if not x or not x.get("succeeded") or psm not in x.get("ocr", {}): return b
    if strict and "identity_fallback" in (x["stages"].get("geometry", {}).get("warnings") or []): return b
    return x["ocr"][psm][metric]
def ci(delta, docs, n=1000):
    ud = np.unique(docs); pd = np.array([delta[docs == u].mean() for u in ud]); rng = np.random.default_rng(42)
    b = [pd[rng.integers(0, len(pd), len(pd))].mean() for _ in range(n)]
    return [float(x) for x in np.percentile(b, [2.5, 97.5])]
def stat(v, base, docs, ref=None):
    d = v - base; lo, hi = ci(d, docs)
    o = dict(n=int(len(v)), mean_cer=float(v.mean()), delta=float(d.mean()), lo=lo, hi=hi,
             dev=float(d[docs % 2 == 0].mean()), test=float(d[docs % 2 == 1].mean()))
    if ref is not None:
        dd = v - ref; l2, h2 = ci(dd, docs); o["vs_frozen"] = dict(mean=float(dd.mean()), lo=l2, hi=h2)
    return o
out = {}
for cond in ("capture_only", "sim_whatsapp_2026"):
    fr = load("native_full/results", cond, "classical"); D = load("v2v3/explore_D", cond, "explore"); A = load("v2v3/explore_A", cond, "explore")
    ids = sorted(i for i in D if i in fr and "A2" in D[i]["variants"] and i in A and "A2" in A[i]["variants"])
    docs = np.array([int(fr[i]["row"]["document_id"]) for i in ids]); base = np.array([fr[i]["baseline"]["psm11"]["cer"] for i in ids])
    ref = np.array([val(fr[i], "C0") for i in ids]); cond_out = {"n": len(ids), "unrestored_cer": float(base.mean())}
    cond_out["frozen_C0"] = stat(ref, base, docs)
    cond_out["frozen_A2"] = stat(np.array([val(fr[i], "A2") for i in ids]), base, docs, ref)
    cond_out["scaled_A2"] = stat(np.array([val(A[i], "A2") for i in ids]), base, docs, ref)
    cond_out["D"] = stat(np.array([val(D[i], "A2") for i in ids]), base, docs, ref)
    cond_out["D_strict"] = stat(np.array([val(D[i], "A2", strict=True) for i in ids]), base, docs, ref)
    bw = np.array([fr[i]["baseline"]["psm11"]["wer"] for i in ids])
    cond_out["wer"] = {"unrestored": float(bw.mean()),
        "frozen_C0": float(np.mean([val(fr[i], "C0", metric="wer") for i in ids])), "D": float(np.mean([val(D[i], "A2", metric="wer") for i in ids]))}
    cond_out["coverage"] = {"frozen_C0": float(np.mean([fr[i]["variants"]["C0"]["succeeded"] for i in ids])),
        "D": float(np.mean([D[i]["variants"]["A2"]["succeeded"] for i in ids])),
        "D_strict": float(np.mean([D[i]["variants"]["A2"]["succeeded"] and "identity_fallback" not in (D[i]["variants"]["A2"]["stages"].get("geometry", {}).get("warnings") or []) for i in ids]))}
    V2 = load("v2v3/full_v2", cond, "classical")
    idv = [i for i in ids if i in V2]
    if idv:
        k = [ids.index(i) for i in idv]
        cond_out["V2"] = stat(np.array([val(V2[i], "C0") for i in idv]), base[k], docs[k], ref[k]); cond_out["V2"]["fail"] = float(1 - np.mean([V2[i]["variants"]["C0"]["succeeded"] for i in idv]))
    V3 = load("v2v3/full_v3", cond, "classical"); idv3 = [i for i in ids if i in V3]
    if idv3:
        k = [ids.index(i) for i in idv3]; cond_out["V3"] = stat(np.array([val(V3[i], "C0") for i in idv3]), base[k], docs[k], ref[k])
        if idv: 
            k2 = [ids.index(i) for i in idv3 if i in V2]; cond_out["V3_vs_V2"] = {"n": len(k2), "v3": float(np.mean([val(V3[ids[j]], "C0") for j in k2])), "v2": float(np.mean([val(V2[ids[j]], "C0") for j in k2])), "base": float(base[k2].mean())}
    out[cond] = cond_out
# V2 on native captures (partial) and on the control
V2n = load("v2v3/full_v2", "capture_only", "classical"); frn = load("native_full/results", "capture_only", "classical")
idn = sorted(i for i in V2n if i in frn); docs = np.array([int(frn[i]["row"]["document_id"]) for i in idn]); base = np.array([frn[i]["baseline"]["psm11"]["cer"] for i in idn])
out["V2_native_partial"] = stat(np.array([val(V2n[i], "C0") for i in idn]), base, docs, np.array([val(frn[i], "C0") for i in idn])); out["V2_native_partial"]["fail"] = float(1 - np.mean([V2n[i]["variants"]["C0"]["succeeded"] for i in idn]))
cc = "resized_nojpeg_control"; frc = load("native_full/results", cc, "classical"); V2c = load("v2v3/full_v2", cc, "classical"); idc = sorted(i for i in V2c if i in frc)
docs = np.array([int(frc[i]["row"]["document_id"]) for i in idc]); base = np.array([frc[i]["baseline"]["psm11"]["cer"] for i in idc]); refc = np.array([val(frc[i], "C0") for i in idc])
out["control"] = {"n": len(idc), "unrestored_cer": float(base.mean()), "frozen_C0": stat(refc, base, docs), "frozen_A2": stat(np.array([val(frc[i], "A2") for i in idc]), base, docs, refc),
                  "V2": stat(np.array([val(V2c[i], "C0") for i in idc]), base, docs, refc)}
# PSM 3
p3 = {}
for cond in ("capture_only", "sim_whatsapp_2026"):
    Dp = load("v2v3/explore_D_psm3", cond, "explore"); Ap = load("v2v3/explore_A2_psm3", cond, "explore"); ff = load("v2v3/full_frozen", cond, "classical")
    ids = sorted(i for i in Dp if "psm3" in Dp[i]["baseline"] and "psm3" in Dp[i]["variants"].get("A2", {}).get("ocr", {}))
    docs = np.array([int(Dp[i]["row"]["document_id"]) for i in ids]); base = np.array([Dp[i]["baseline"]["psm3"]["cer"] for i in ids])
    o = {"n": len(ids), "unrestored_cer": float(base.mean()), "D": stat(np.array([val(Dp[i], "A2", "psm3") for i in ids]), base, docs)}
    ida = [i for i in ids if i in Ap and "psm3" in Ap[i]["variants"].get("A2", {}).get("ocr", {})]
    k = [ids.index(i) for i in ida]; o["scaled_A2"] = stat(np.array([val(Ap[i], "A2", "psm3") for i in ida]), base[k], docs[k])
    idf = [i for i in ids if i in ff and "psm3" in ff[i]["variants"].get("C0", {}).get("ocr", {})]
    k = [ids.index(i) for i in idf]; refp = np.array([val(ff[i], "C0", "psm3") for i in idf])
    o["common_with_frozen"] = {"n": len(idf), "unrestored_cer": float(base[k].mean()), "frozen_C0": stat(refp, base[k], docs[k]),
                               "D": stat(np.array([val(Dp[i], "A2", "psm3") for i in idf]), base[k], docs[k], refp)}
    p3[cond] = o
out["psm3"] = p3
# window sweep
sw = {}
for w, d in {25: "explore_D", 35: "explore_S35", 51: "explore_S51", 75: "explore_S75", 101: "explore_S101"}.items():
    row = {}
    for cond in ("capture_only", "sim_whatsapp_2026"):
        recs = load(f"v2v3/{d}", cond, "explore"); ids = sorted(i for i in recs if "A2" in recs[i]["variants"])[:]
        ids400 = [i for i in ids if i in load(f"v2v3/explore_S35", cond, "explore")]
        docs = np.array([int(recs[i]["row"]["document_id"]) for i in ids400]); base = np.array([recs[i]["baseline"]["psm11"]["cer"] for i in ids400]); v = np.array([val(recs[i], "A2") for i in ids400])
        dd = v - base; row[cond] = dict(n=len(ids400), all=float(dd.mean()), dev=float(dd[docs % 2 == 0].mean()), test=float(dd[docs % 2 == 1].mean()))
    sw[w] = row
out["sauvola_window_sweep"] = sw
json.dump(out, open(R + "v2v3/report_numbers.json", "w"), indent=1)

# --- figures -----------------------------------------------------------------
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
rows = list(csv.DictReader(open(R + "native_full/aggregated/overall_vs_baseline.csv")))
conds = [("capture_only", "Capture only (native)"), ("sim_whatsapp_2026", "Simulated WhatsApp"), ("resized_nojpeg_control", "Resize only, no JPEG (control)")]
cfgs = ["C0", "C3", "C4", "C34", "A1", "A2", "A3", "A4"]
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True)
for ax, (c, title) in zip(axes, conds):
    for y, cf in enumerate(cfgs):
        r = [x for x in rows if x["condition"] == c and x["config"] == cf and x["grouping"] == "overall"]
        if not r: continue
        r = r[0]; m, lo, hi = float(r["delta_cer"]), float(r["delta_cer_ci_lo"]), float(r["delta_cer_ci_hi"])
        col = "#c0392b" if cf in ("C4", "C34") else ("#2874a6" if cf == "C3" else "#566573")
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=4, capsize=2)
    ax.axvline(0, color="k", lw=0.6); ax.set_title(title, fontsize=8); ax.set_yticks(range(len(cfgs))); ax.set_yticklabels(cfgs); ax.invert_yaxis(); ax.set_xlim(-0.3, 0.55)
fig.supxlabel("Change in mean CER vs. unrestored input (negative = better)", fontsize=8); fig.tight_layout(); fig.savefig(FIG + "smartdoc_delta.pdf"); fig.savefig(FIG + "smartdoc_delta.png", dpi=200)

labels = [("frozen_C0", "Frozen C0"), ("frozen_A2", "Frozen A2 (no illum.)"), ("scaled_A2", "Scaled geom. + A2"), ("D", "D: scaled + A2 + Sauvola 25"), ("V2", "V2 schema")]
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True, constrained_layout=True)
for ax, (c, title) in zip(axes, conds[:2]):
    for y, (k, lab) in enumerate(labels):
        if k not in out[c] or (k == "V2" and c == "capture_only"): continue   # V2 on native captures is partial (365 images) and off the scale
        s_ = out[c][k]; col = "#1e8449" if k == "D" else "#566573"
        ax.errorbar(s_["delta"], y, xerr=[[s_["delta"] - s_["lo"]], [s_["hi"] - s_["delta"]]], fmt="o", color=col, ms=4, capsize=2)
        ax.text(s_["delta"], y - 0.3, f"{s_['delta']:+.3f}", ha="center", va="bottom", fontsize=6.5)
    if c == "capture_only": ax.text(-0.44, 4, "V2: n/a at native size", fontsize=6.5, va="center", style="italic")
    ax.axvline(0, color="k", lw=0.6); ax.set_title(title, fontsize=8); ax.set_yticks(range(len(labels))); ax.set_yticklabels([l for _, l in labels], fontsize=7); ax.invert_yaxis(); ax.set_xlim(-0.46, 0.2)
fig.supxlabel("Change in mean CER vs. unrestored input (negative = better); 95% document-bootstrap interval", fontsize=7.5)
fig.savefig(FIG + "improved_variants.pdf"); fig.savefig(FIG + "improved_variants.png", dpi=200)
print("ok")

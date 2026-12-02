#!/usr/bin/env python
"""Redraw the report figures from outputs/smartdoc_qa/v2v3/report_numbers.json (no record loading)."""
import csv, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R = "outputs/smartdoc_qa/"
FIG = "report/figures/"
out = json.load(open(R + "v2v3/report_numbers.json"))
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

#!/usr/bin/env python
"""Charts for the final presentation, drawn in the deck palette (reads the aggregated SmartDoc-QA tables and report_numbers.json)."""
import csv, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
NAVY, RUST, AMBER, GRAY, CREAM, INK = "#14213D", "#B4531B", "#F2A65A", "#7A8496", "#F6F4EE", "#14213D"
OUT = "slides/assets/"
plt.rcParams.update({"font.size": 12, "axes.facecolor": CREAM, "figure.facecolor": CREAM, "savefig.facecolor": CREAM,
                     "axes.edgecolor": GRAY, "axes.spines.top": False, "axes.spines.right": False, "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})

# 1. frozen SmartDoc-QA chart (3 conditions)
rows = list(csv.DictReader(open("outputs/smartdoc_qa/native_full/aggregated/overall_vs_baseline.csv")))
conds = [("capture_only", "Capture only (native)"), ("sim_whatsapp_2026", "Simulated WhatsApp"), ("resized_nojpeg_control", "Resize only, no JPEG")]
cfgs = ["C0", "C3", "C4", "C34", "A1", "A2", "A3", "A4"]
fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.7), sharey=True, constrained_layout=True)
for ax, (c, title) in zip(axes, conds):
    for y, cf in enumerate(cfgs):
        r = [x for x in rows if x["condition"] == c and x["config"] == cf and x["grouping"] == "overall"][0]
        m, lo, hi = float(r["delta_cer"]), float(r["delta_cer_ci_lo"]), float(r["delta_cer_ci_hi"])
        col = RUST if cf in ("C4", "C34") else NAVY
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ms=6, capsize=3, lw=1.6)
    ax.axvline(0, color=INK, lw=1); ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_yticks(range(len(cfgs))); ax.set_yticklabels(cfgs); ax.invert_yaxis(); ax.set_xlim(-0.3, 0.55); ax.grid(axis="x", color="#D9D4C7", lw=0.6)
fig.supxlabel("Change in mean CER vs. the unrestored input (negative = better)", fontsize=12)
fig.savefig(OUT + "smartdoc_frozen.png", dpi=200); plt.close(fig)

# 2. improved variants
d = json.load(open("outputs/smartdoc_qa/v2v3/report_numbers.json"))
labels = [("frozen_C0", "Frozen C0"), ("frozen_A2", "Frozen, no illumination (A2)"), ("scaled_A2", "Scaled geometry + A2"), ("D", "Scaled + A2 + Sauvola 25"), ("V2", "V2 schema")]
fig, axes = plt.subplots(1, 2, figsize=(8.8, 5.0), sharey=True, constrained_layout=True)
for ax, (c, title) in zip(axes, [("capture_only", "Native captures"), ("sim_whatsapp_2026", "Simulated WhatsApp")]):
    for y, (k, lab) in enumerate(labels):
        if k not in d[c] or (k == "V2" and c == "capture_only"): continue
        s = d[c][k]; col = AMBER if k == "D" else NAVY
        ax.errorbar(s["delta"], y, xerr=[[s["delta"] - s["lo"]], [s["hi"] - s["delta"]]], fmt="o", color=col, ms=8 if k == "D" else 6, capsize=3, lw=1.8,
                    markeredgecolor=NAVY if k == "D" else col)
        ax.text(s["delta"], y - 0.3, f"{s['delta']:+.3f}", ha="center", va="bottom", fontsize=10, fontweight="bold" if k == "D" else "normal")
    if c == "capture_only": ax.text(-0.44, 4, "V2: n/a at native size", fontsize=10, va="center", style="italic", color=GRAY)
    ax.axvline(0, color=INK, lw=1); ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_yticks(range(len(labels))); ax.set_yticklabels([l for _, l in labels]); ax.invert_yaxis(); ax.set_xlim(-0.46, 0.2); ax.grid(axis="x", color="#D9D4C7", lw=0.6)
fig.supxlabel("Change in mean CER vs. unrestored input (negative = better) · all 4,260 images", fontsize=11)
fig.savefig(OUT + "improved_variants.png", dpi=200); plt.close(fig)
print("figures ok")

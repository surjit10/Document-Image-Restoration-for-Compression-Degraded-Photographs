#!/usr/bin/env python
"""Sauvola window sweep (scaled geometry + A2, k=0.15) on the first 400 images; selection on DEV (even-id) documents."""
import json, glob, numpy as np
R = "outputs/smartdoc_qa/v2v3/"
SRC = {25: "explore_D", 35: "explore_S35", 51: "explore_S51", 75: "explore_S75", 101: "explore_S101"}
def load(d, c):
    out = {}
    for f in glob.glob(f"{R}{d}/records/{c}/explore/*.json"):
        r = json.load(open(f))
        if not r.get("error") and "A2" in r["variants"]:
            out[r["image_id"]] = r
    return out
def cer(r):
    x = r["variants"]["A2"]
    return x["ocr"]["psm11"]["cer"] if x.get("succeeded") else r["baseline"]["psm11"]["cer"]
data = {(w, c): load(d, c) for w, d in SRC.items() for c in ("capture_only", "sim_whatsapp_2026")}
# frozen C0 reference
def frozen(c):
    o = {}
    for f in glob.glob(f"outputs/smartdoc_qa/native_full/results/records/{c}/classical/*.json"):
        r = json.load(open(f)); o[r["image_id"]] = r
    return o
fz = {c: frozen(c) for c in ("capture_only", "sim_whatsapp_2026")}
common = {c: set.intersection(*[set(data[(w, c)]) for w in SRC if data[(w, c)]]) for c in ("capture_only", "sim_whatsapp_2026")}
print({c: len(v) for c, v in common.items()}, "common images per condition (400 requested)")
print(f"{'window':>6s} | " + " | ".join(f"{c[:7]:>7s} all  dev  test" for c in ("capture_only", "sim_whatsapp_2026")) + " | dev mean")
best = None
for w in SRC:
    cells, devs = [], []
    for c in ("capture_only", "sim_whatsapp_2026"):
        ids = sorted(common[c])
        if not ids: cells.append("   n/a"); continue
        base = np.array([data[(w, c)][i]["baseline"]["psm11"]["cer"] for i in ids])
        v = np.array([cer(data[(w, c)][i]) for i in ids])
        docs = np.array([int(data[(w, c)][i]["row"]["document_id"]) for i in ids])
        d = v - base
        cells.append(f"{d.mean():+.3f} {d[docs % 2 == 0].mean():+.3f} {d[docs % 2 == 1].mean():+.3f}")
        devs.append(d[docs % 2 == 0].mean())
    dm = np.mean(devs) if devs else float("nan")
    if best is None or dm < best[1]: best = (w, dm)
    print(f"{w:6d} | " + " | ".join(cells) + f" | {dm:+.3f}")
print("selected on DEV:", best)

#!/usr/bin/env python
"""Compare exploratory restoration variants against the frozen C0 and the unrestored input (PSM 11 CER).

Failure-inclusive: an image a variant could not process counts as the unrestored input. "strict" additionally counts images that only
passed through the identity geometry fallback as unrestored (so it is comparable with the frozen pipeline's failures).
Dev/test split of documents (pre-registered): dev = even document id, test = odd.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

import numpy as np

ROOT = Path("outputs/smartdoc_qa")
SOURCES = {  # label -> (results dir, group, variant)
    "frozen_C0 (native_full)": ("native_full/results", "classical", "C0"),
    "frozen_A2 (native_full)": ("native_full/results", "classical", "A2"),
    "frozen_A4 (native_full)": ("native_full/results", "classical", "A4"),
    "V2_C0": ("v2v3/full_v2", "classical", "C0"),
    "A_scaled_C0": ("v2v3/explore_A", "explore", "C0"),
    "A_scaled_A2": ("v2v3/explore_A", "explore", "A2"),
    "A_scaled_A24": ("v2v3/explore_A", "explore", "A24"),
    "B_scaled_illum151_C0": ("v2v3/explore_B", "explore", "C0"),
    "B_scaled_illum151_A24": ("v2v3/explore_B", "explore", "A24"),
    "D_scaled_sauvola25_A2": ("v2v3/explore_D", "explore", "A2"),
    "C_shadow_clahe_C0": ("v2v3/explore_C", "explore", "C0"),
    "C_shadow_clahe_A4": ("v2v3/explore_C", "explore", "A4"),
}


def load(root: Path, condition: str, group: str) -> dict[str, dict]:
    out = {}
    for f in (root / "records" / condition / group).glob("*.json"):
        try:
            r = json.loads(f.read_text())
        except Exception:
            continue
        if not r.get("error"):
            out[r["image_id"]] = r
    return out


def value(rec: dict, variant: str, strict: bool, psm: str = "psm11") -> tuple[float, bool]:
    """-> (CER, processed). Unprocessed images take the unrestored CER."""
    base = rec["baseline"][psm]["cer"]
    v = rec["variants"].get(variant)
    if not v or not v.get("succeeded") or psm not in v.get("ocr", {}):
        return base, False
    if strict and "identity_fallback" in (v["stages"].get("geometry", {}).get("warnings") or []):
        return base, False
    return v["ocr"][psm]["cer"], True


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/smartdoc_qa/v2v3/explore_compare.json")
    ap.add_argument("--exclude", nargs="*", default=[], help="label prefixes to leave out (so the common image set can be larger)")
    args = ap.parse_args()
    result = {}
    for condition in ("capture_only", "sim_whatsapp_2026"):
        data = {}
        for label, (d, group, variant) in SOURCES.items():
            recs = load(ROOT / d, condition, group)
            if recs and not any(label.startswith(x) for x in args.exclude):
                data[label] = recs
        if "frozen_C0 (native_full)" not in data:
            continue
        # images present in every available non-V2 source (the explore runs may cover different image counts)
        ids_by = {k: {i for i, r in v.items() if variant_ok(r, SOURCES[k][2])} for k, v in data.items()}
        print(f"\n=== {condition} ===")
        header = f"{'variant':26s} {'n':>5s} {'fail%':>6s} {'CER(base)':>9s} {'CER':>6s} {'dCER':>7s}  dev   test  | strict: fail% dCER"
        print(header)
        result[condition] = {}
        common = None
        for label in data:
            if label.startswith("frozen_A") or label == "V2_C0":
                continue
            common = ids_by[label] if common is None else common & ids_by[label]
        for label, recs in data.items():
            ids = sorted(set(recs) & common) if common else sorted(recs)
            variant = SOURCES[label][2]
            row = {}
            for strict in (False, True):
                vals = [value(recs[i], variant, strict) for i in ids]
                base = [recs[i]["baseline"]["psm11"]["cer"] for i in ids]
                cer = [v[0] for v in vals]
                failp = 100 * (1 - np.mean([v[1] for v in vals]))
                delta = [c - b for c, b in zip(cer, base)]
                dev = [d for i, d in zip(ids, delta) if int(recs[i]["row"]["document_id"]) % 2 == 0]
                test = [d for i, d in zip(ids, delta) if int(recs[i]["row"]["document_id"]) % 2 == 1]
                row["strict" if strict else "lenient"] = dict(
                    n=len(ids), fail_pct=failp, base=float(np.mean(base)), cer=float(np.mean(cer)), dcer=float(np.mean(delta)),
                    dev=float(np.mean(dev)) if dev else None, test=float(np.mean(test)) if test else None)
            a, b = row["lenient"], row["strict"]
            print(f"{label:26s} {a['n']:5d} {a['fail_pct']:6.1f} {a['base']:9.3f} {a['cer']:6.3f} {a['dcer']:+7.3f}  "
                  f"{a['dev'] if a['dev'] is not None else float('nan'):+.3f} {a['test'] if a['test'] is not None else float('nan'):+.3f} | "
                  f"{b['fail_pct']:6.1f} {b['dcer']:+7.3f}")
            if label != "frozen_C0 (native_full)":
                ref = data["frozen_C0 (native_full)"]
                diffs = {}
                for i in ids:
                    cv = value(recs[i], variant, False)[0]
                    cr = value(ref[i], "C0", False)[0]
                    diffs.setdefault(int(recs[i]["row"]["document_id"]), []).append(cv - cr)
                per_doc = np.array([np.mean(v) for v in diffs.values()])
                rng = np.random.default_rng(42)
                boots = [per_doc[rng.integers(0, len(per_doc), len(per_doc))].mean() for _ in range(1000)]
                row["vs_frozen_C0"] = dict(mean=float(np.mean([x for v in diffs.values() for x in v])),
                                           lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)))
                print(f"{'':26s}   vs frozen C0: {row['vs_frozen_C0']['mean']:+.3f} [{row['vs_frozen_C0']['lo']:+.3f}, {row['vs_frozen_C0']['hi']:+.3f}] (documents bootstrap)")
            result[condition][label] = row
    Path(args.out).write_text(json.dumps(result, indent=1))


def variant_ok(rec: dict, variant: str) -> bool:
    return variant in rec.get("variants", {})


if __name__ == "__main__":
    main()

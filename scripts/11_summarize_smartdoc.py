#!/usr/bin/env python3
"""Aggregate per-image SmartDoc-QA records into tables by category/distortion."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluation.statistics import paired_bootstrap_interval

GROUPINGS = {
    "overall": lambda r: "all",
    "category": lambda r: r["row"]["category"],
    "distortion_family": lambda r: r["row"]["distortion_family"],
    "category_x_family": lambda r: f'{r["row"]["category"]} | {r["row"]["distortion_family"]}',
    "blur_kind": lambda r: r["row"]["blur_kind"],
    "viewing_geometry": lambda r: "parallel" if (r["row"]["angle_a"], r["row"]["angle_b"]) == ("0", "0") else "tilted",
    "light": lambda r: "L" + r["row"]["light"],
    "phone": lambda r: r["row"]["phone"],
    "document": lambda r: f'D{int(r["row"]["document_id"]):02d} ({r["row"]["category"]})',
}


def load_records(run_dir: Path, first: int | None = None) -> list[dict[str, Any]]:
    """Load per-image records; ``first`` keeps the first N images of the run's
    processing order (a random sample when the run used --shuffle)."""

    if first is None:
        paths = sorted((run_dir / "records").glob("*.json"))
    else:
        ids = json.loads((run_dir / "selection.json").read_text(encoding="utf-8"))["image_ids"][:first]
        paths = [run_dir / "records" / f"{i}.json" for i in ids]
        missing = [p.name for p in paths if not p.exists()]
        if missing:
            raise SystemExit(f"{len(missing)} of the first {first} records are missing, e.g. {missing[0]}")
    return [json.loads(p.read_text(encoding="utf-8")) for p in paths]


def per_image_rows(records: list[dict[str, Any]], variant: str, ocr: str, metric: str):
    rows = []
    for r in records:
        if r.get("error") or variant not in r.get("variants", {}):
            continue
        v = r["variants"][variant]
        if not v.get("succeeded") or "ocr" not in v:
            continue
        base = r["baseline"][ocr][metric]
        after = v["ocr"][ocr][metric]
        if base is None or after is None:
            continue
        rows.append((r, base, after))
    return rows


def summarize(records, variant, ocr, metric, seed):
    tables: dict[str, list[dict[str, Any]]] = {}
    data = per_image_rows(records, variant, ocr, metric)
    attempted = [r for r in records if not r.get("error")]
    for grouping, key in GROUPINGS.items():
        totals: dict[str, int] = {}
        for r in attempted:
            totals[key(r)] = totals.get(key(r), 0) + 1
        buckets: dict[str, list[tuple[Any, float, float]]] = {}
        for item in data:
            buckets.setdefault(key(item[0]), []).append(item)
        out = []
        for name in sorted(buckets):
            items = buckets[name]
            base = np.array([i[1] for i in items])
            after = np.array([i[2] for i in items])
            delta = after - base
            documents = [i[0]["row"]["document_id"] for i in items]
            ci = paired_bootstrap_interval(
                delta, resamples=1000, confidence=0.95, seed=seed, groups=documents
            )
            out.append({
                "group": name, "n_images_total": totals.get(name, len(items)),
                "n_pipeline_failed": totals.get(name, len(items)) - len(items),
                "n_images": len(items), "n_documents": len(set(documents)),
                f"baseline_mean_{metric}": round(float(base.mean()), 4),
                f"baseline_median_{metric}": round(float(np.median(base)), 4),
                f"{variant}_mean_{metric}": round(float(after.mean()), 4),
                f"{variant}_median_{metric}": round(float(np.median(after)), 4),
                "mean_delta": round(float(delta.mean()), 4),
                "delta_ci95_low": round(ci.lower, 4), "delta_ci95_high": round(ci.upper, 4),
                "improved": int((delta < -1e-12).sum()), "worsened": int((delta > 1e-12).sum()),
                "unchanged": int((np.abs(delta) <= 1e-12).sum()),
            })
        tables[grouping] = out
    return tables


def write_outputs(run_dir: Path, records, variants, ocrs, seed) -> None:
    out = run_dir / "summary"
    out.mkdir(exist_ok=True)
    lines = ["# SmartDoc-QA experiment summary", ""]
    errors = [r for r in records if r.get("error")]
    lines.append(f"Records: {len(records)}; image-level errors: {len(errors)}")
    for variant in variants:
        failed = [r["image_id"] for r in records if not r.get("error")
                  and not r["variants"].get(variant, {}).get("succeeded")]
        lines.append(f"- {variant}: pipeline failures on {len(failed)} image(s)")
    lines.append("")
    for ocr in ocrs:
        for variant in variants:
            for metric in ("cer", "wer"):
                tables = summarize(records, variant, ocr, metric, seed)
                for grouping, table in tables.items():
                    if not table:
                        continue
                    name = f"{ocr}_{variant}_{metric}_by_{grouping}"
                    with (out / f"{name}.csv").open("w", newline="", encoding="utf-8") as h:
                        w = csv.DictWriter(h, fieldnames=list(table[0]))
                        w.writeheader()
                        w.writerows(table)
                    if grouping in ("overall", "category", "distortion_family", "category_x_family"):
                        lines.append(f"## {ocr} | {variant} vs baseline | {metric.upper()} | by {grouping}")
                        lines.append("")
                        cols = list(table[0])
                        lines.append("| " + " | ".join(cols) + " |")
                        lines.append("|" + "---|" * len(cols))
                        for row in table:
                            lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
                        lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")

    with (out / "per_image.csv").open("w", newline="", encoding="utf-8") as h:
        cols = ["image_id", "phone", "document_id", "category", "distortion_family",
                "distortion_type", "light", "angle_a", "angle_b", "blur_kind"]
        extra = []
        for ocr in ocrs:
            extra += [f"{ocr}_baseline_cer", f"{ocr}_baseline_wer"]
            for v in variants:
                extra += [f"{ocr}_{v}_cer", f"{ocr}_{v}_wer"]
        extra += ["geometry_status", "page_quad_found", "geometry_angle_deg",
                  "pipeline_ms", "total_seconds", "error"]
        w = csv.DictWriter(h, fieldnames=cols + extra)
        w.writeheader()
        for r in records:
            row = {c: r["row"][c] for c in cols}
            row["error"] = r.get("error") or ""
            row["total_seconds"] = r.get("total_seconds")
            if not r.get("error"):
                for ocr in ocrs:
                    row[f"{ocr}_baseline_cer"] = r["baseline"][ocr]["cer"]
                    row[f"{ocr}_baseline_wer"] = r["baseline"][ocr]["wer"]
                    for v in variants:
                        o = r["variants"].get(v, {}).get("ocr", {}).get(ocr)
                        row[f"{ocr}_{v}_cer"] = o["cer"] if o else ""
                        row[f"{ocr}_{v}_wer"] = o["wer"] if o else ""
                first = r["variants"].get(variants[0], {})
                geo = first.get("stages", {}).get("geometry", {})
                row["geometry_status"] = geo.get("status", "")
                row["page_quad_found"] = geo.get("page_quadrilateral_found", "")
                row["geometry_angle_deg"] = geo.get("median_angle_degrees", "")
                row["pipeline_ms"] = first.get("pipeline_runtime_ms", "")
            w.writerow(row)

    # stage status counts and runtime profile
    counts: dict[str, dict[str, int]] = {}
    runtimes: dict[str, list[float]] = {}
    for r in records:
        if r.get("error"):
            continue
        for v in variants:
            run = r["variants"].get(v, {})
            for stage, info in run.get("stages", {}).items():
                counts.setdefault(f"{v}:{stage}", {}).setdefault(info["status"], 0)
                counts[f"{v}:{stage}"][info["status"]] += 1
                runtimes.setdefault(f"{v}:{stage}", []).append(info["runtime_ms"])
        for ocr in ocrs:
            runtimes.setdefault(f"ocr_{ocr}:baseline", []).append(r["baseline"][ocr]["ocr_runtime_ms"])
    prof = {
        k: {"status_counts": counts.get(k, {}),
            "mean_ms": round(float(np.mean(v)), 1), "p95_ms": round(float(np.percentile(v, 95)), 1)}
        for k, v in sorted(runtimes.items())
    }
    (out / "stage_profile.json").write_text(json.dumps(prof, indent=1), encoding="utf-8")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--variants", nargs="+", default=["C0"])
    p.add_argument("--ocr", nargs="+", default=["psm11"])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--first", type=int, help="only the first N images in processing order")
    a = p.parse_args()
    records = load_records(a.run_dir, a.first)
    write_outputs(a.run_dir, records, a.variants, a.ocr, a.seed)
    print(f"Wrote {a.run_dir / 'summary'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

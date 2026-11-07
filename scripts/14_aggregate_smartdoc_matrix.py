#!/usr/bin/env python3
"""Aggregate the SmartDoc-QA experiment matrix into audited tables and figures.

Reads ``<results>/records/<condition>/<group>/<image_id>.json`` written by
``scripts/12_run_smartdoc_matrix.py`` and the manifest (the denominator is the
manifest, so images that were never attempted are counted, not ignored).

Definitions
-----------
* ok            : record present, pipeline succeeded, OCR produced a defined metric.
* pipeline_failed / ocr_error / record_error / not_attempted: reported explicitly.
* Conditional performance: paired differences on images where BOTH the
  configuration and its condition's baseline are ok.
* Failure-inclusive sensitivity (clearly labelled): a failed configuration is
  scored as "no restoration" (difference 0). This is only a bound on overall
  usefulness; it is not how any configuration is defined.
* Paired differences are (configuration - reference); negative CER/WER is better.
* Bootstrap: 1000 resamples, 95% percentile interval, seed 42, resampling whole
  documents (the 30 documents are the independent units).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.dataset.smartdoc_qa import read_manifest
from src.evaluation.statistics import paired_bootstrap_interval

CONDITIONS = ("capture_only", "sim_whatsapp_2026")  # the required matrix
CONTROL = "resized_nojpeg_control"  # resolution-matched, JPEG-free sensitivity control (optional)
ALL_CONDITIONS = (*CONDITIONS, CONTROL)
CONFIGS = ("baseline", "C0", "C3", "C4", "C34", "A1", "A2", "A3", "A4")
GROUP_OF = {"baseline": "classical", "C0": "classical", "A1": "classical", "A2": "classical",
            "A3": "classical", "A4": "classical", "C3": "learned", "C4": "learned", "C34": "learned"}
PRIMARY = "psm11"
CONFIGS_WITH_BASELINE = ("baseline", *CONFIGS)
SEED, RESAMPLES = 42, 1000

GROUPINGS: dict[str, Callable[[dict[str, str]], str]] = {
    "overall": lambda r: "all",
    "category": lambda r: r["category"],
    "document": lambda r: f"D{int(r['document_id']):02d}",
    "distortion_family": lambda r: r["distortion_family"],
    "light": lambda r: "L" + r["light"],
    "blur_kind": lambda r: r["blur_kind"],
    "viewing_geometry": lambda r: "parallel" if (r["angle_a"], r["angle_b"]) == ("0", "0") else "tilted",
    "phone": lambda r: r["phone_model"],
    "blur_x_geometry": lambda r: f"{r['blur_kind']} | " + ("parallel" if (r["angle_a"], r["angle_b"]) == ("0", "0") else "tilted"),
    "blur_x_light": lambda r: f"{r['blur_kind']} | L{r['light']}",
    "category_x_blur": lambda r: f"{r['category']} | {r['blur_kind']}",
}


def load_records(results: Path) -> dict[tuple[str, str], dict[str, dict]]:
    out: dict[tuple[str, str], dict[str, dict]] = {}
    for condition in ALL_CONDITIONS:
        for group in ("classical", "learned"):
            folder = results / "records" / condition / group
            items = {}
            if folder.is_dir():
                for path in folder.glob("*.json"):
                    try:
                        data = json.loads(path.read_text(encoding="utf-8"))
                    except json.JSONDecodeError:
                        continue
                    items[data["image_id"]] = data
            out[(condition, group)] = items
    return out


def cell(records, condition, config, image_id, metric, ocr=PRIMARY):
    """Return (status, value, detail) for one (condition, config, image, metric)."""
    record = records[(condition, GROUP_OF[config])].get(image_id)
    if record is None:
        return "not_attempted", None, None
    if record.get("error"):
        return "record_error", None, record["error"]
    if config == "baseline":
        base = record.get("baseline")
        if not base or "error" in base:
            return "ocr_error", None, (base or {}).get("error", "missing")
        value = base[ocr][metric]
        return ("ok", value, None) if value is not None else ("ocr_error", None, "undefined metric")
    variant = record.get("variants", {}).get(config)
    if variant is None:
        return "not_attempted", None, None
    if not variant["succeeded"]:
        return "pipeline_failed", None, variant.get("stopped_after") or "unknown"
    if "ocr" not in variant:
        return "ocr_error", None, variant.get("ocr_error", "missing")
    value = variant["ocr"][ocr][metric]
    return ("ok", value, None) if value is not None else ("ocr_error", None, "undefined metric")


def boot(values: np.ndarray, groups: list[str], with_ci: bool = True) -> tuple[float, float, float]:
    if len(values) == 0:
        return math.nan, math.nan, math.nan
    if not with_ci or len(set(groups)) < 2:
        return float(values.mean()), math.nan, math.nan
    ci = paired_bootstrap_interval(values, resamples=RESAMPLES, confidence=0.95, seed=SEED, groups=groups)
    return ci.estimate, ci.lower, ci.upper


def fmt(x: Any, digits: int = 4) -> Any:
    if isinstance(x, float):
        return "" if math.isnan(x) else round(x, digits)
    return x


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: fmt(v) for k, v in row.items()})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/smartdoc_qa.csv"))
    p.add_argument("--sim-root", type=Path, help="folder holding <preset>/<image_id>.sim.json sidecars")
    p.add_argument("--preliminary-dir", type=Path, help="2048 px preliminary run (records/) for the comparison section")
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    manifest = read_manifest(args.manifest)
    meta = {r["image_id"]: r for r in manifest}
    ids = [r["image_id"] for r in manifest]
    records = load_records(args.results_dir)
    has_control = any(records[(CONTROL, g)] for g in ("classical", "learned"))
    CONDS = list(ALL_CONDITIONS if has_control else CONDITIONS)  # conditions present in this analysis
    docs = {i: meta[i]["document_id"] for i in ids}

    # ---------------- tidy per-image table (long format) ----------------
    long_rows = []
    status: dict[tuple[str, str, str], str] = {}
    cer: dict[tuple[str, str, str], float] = {}
    wer: dict[tuple[str, str, str], float] = {}
    for c in CONDS:
        for cfg in CONFIGS:
            for i in ids:
                s, v, d = cell(records, c, cfg, i, "cer")
                _, w, _ = cell(records, c, cfg, i, "wer")
                status[(c, cfg, i)] = s
                if s == "ok":
                    cer[(c, cfg, i)] = v
                    wer[(c, cfg, i)] = w
                long_rows.append({"condition": c, "config": cfg, "image_id": i, "document_id": docs[i],
                                  "category": meta[i]["category"], "distortion_family": meta[i]["distortion_family"],
                                  "light": meta[i]["light"], "blur_kind": meta[i]["blur_kind"],
                                  "phone": meta[i]["phone_model"], "status": s, "detail": d or "",
                                  "cer_psm11": v if s == "ok" else "", "wer_psm11": w if s == "ok" else ""})
    write_csv(out / "per_image_long.csv", long_rows)

    # ---------------- coverage ----------------
    coverage = []
    for c in CONDS:
        for cfg in CONFIGS:
            counts = {k: 0 for k in ("ok", "pipeline_failed", "ocr_error", "record_error", "not_attempted")}
            for i in ids:
                counts[status[(c, cfg, i)]] += 1
            attempted = len(ids) - counts["not_attempted"]
            coverage.append({"condition": c, "config": cfg, "manifest_images": len(ids), "attempted": attempted,
                             **counts, "pipeline_failure_rate_of_attempted":
                             (counts["pipeline_failed"] / attempted) if attempted else math.nan})
    write_csv(out / "coverage.csv", coverage)

    # ---------------- helpers ----------------
    def paired(c1, cfg1, c0, cfg0, subset, metric_store):
        keep = [i for i in subset if (c1, cfg1, i) in metric_store and (c0, cfg0, i) in metric_store]
        a = np.array([metric_store[(c1, cfg1, i)] for i in keep])
        b = np.array([metric_store[(c0, cfg0, i)] for i in keep])
        return keep, a, b

    # ---------------- stratified: config vs same-condition baseline ----------------
    strat_rows, overall_rows = [], []
    for grouping, key in GROUPINGS.items():
        buckets: dict[str, list[str]] = {}
        for i in ids:
            buckets.setdefault(key(meta[i]), []).append(i)
        for gname, subset in sorted(buckets.items()):
            for c in CONDS:
                for cfg in CONFIGS[1:]:
                    n_total = len(subset)
                    n_failed = sum(status[(c, cfg, i)] == "pipeline_failed" for i in subset)
                    n_missing = sum(status[(c, cfg, i)] in ("not_attempted", "record_error") for i in subset)
                    row = {"grouping": grouping, "group": gname, "condition": c, "config": cfg,
                           "n_images": n_total, "n_pipeline_failed": n_failed, "n_not_completed": n_missing}
                    for metric, store in (("cer", cer), ("wer", wer)):
                        keep, a, b = paired(c, cfg, c, "baseline", subset, store)
                        d = a - b
                        m, lo, hi = boot(d, [docs[i] for i in keep], with_ci=(grouping != "document"))
                        row.update({f"n_paired_{metric}": len(keep),
                                    f"baseline_mean_{metric}": float(b.mean()) if len(b) else math.nan,
                                    f"config_mean_{metric}": float(a.mean()) if len(a) else math.nan,
                                    f"baseline_median_{metric}": float(np.median(b)) if len(b) else math.nan,
                                    f"config_median_{metric}": float(np.median(a)) if len(a) else math.nan,
                                    f"delta_{metric}": m, f"delta_{metric}_ci_lo": lo, f"delta_{metric}_ci_hi": hi,
                                    f"improved_{metric}": int((d < -1e-12).sum()), f"worsened_{metric}": int((d > 1e-12).sum())})
                    # failure-inclusive sensitivity (failed or missing config -> no restoration, delta 0)
                    keep_b = [i for i in subset if (c, "baseline", i) in cer]
                    dd = [(cer[(c, cfg, i)] - cer[(c, "baseline", i)]) if (c, cfg, i) in cer else 0.0 for i in keep_b]
                    row["delta_cer_failure_counted_as_no_restoration"] = float(np.mean(dd)) if dd else math.nan
                    strat_rows.append(row)
                    if grouping == "overall":
                        overall_rows.append(row)
    write_csv(out / "stratified_vs_baseline.csv", strat_rows)
    write_csv(out / "overall_vs_baseline.csv", overall_rows)
    for grouping in GROUPINGS:
        write_csv(out / f"by_{grouping}.csv", [r for r in strat_rows if r["grouping"] == grouping])

    # baseline levels (absolute OCR quality of the unrestored input) by condition
    baseline_rows = []
    for grouping, key in GROUPINGS.items():
        buckets = {}
        for i in ids:
            buckets.setdefault(key(meta[i]), []).append(i)
        for gname, subset in sorted(buckets.items()):
            for c in CONDS:
                vals = [cer[(c, "baseline", i)] for i in subset if (c, "baseline", i) in cer]
                valsw = [wer[(c, "baseline", i)] for i in subset if (c, "baseline", i) in wer]
                baseline_rows.append({"grouping": grouping, "group": gname, "condition": c, "n": len(vals),
                                      "mean_cer": float(np.mean(vals)) if vals else math.nan,
                                      "median_cer": float(np.median(vals)) if vals else math.nan,
                                      "mean_wer": float(np.mean(valsw)) if valsw else math.nan,
                                      "median_wer": float(np.median(valsw)) if valsw else math.nan})
    write_csv(out / "baseline_levels.csv", baseline_rows)

    # ---------------- effect of compression (sim - capture) ----------------
    compression_rows = []
    for grouping, key in GROUPINGS.items():
        buckets = {}
        for i in ids:
            buckets.setdefault(key(meta[i]), []).append(i)
        for gname, subset in sorted(buckets.items()):
            for cfg in CONFIGS:
                for metric, store in (("cer", cer), ("wer", wer)):
                    keep, a, b = paired("sim_whatsapp_2026", cfg, "capture_only", cfg, subset, store)
                    d = a - b
                    m, lo, hi = boot(d, [docs[i] for i in keep], with_ci=(grouping != "document"))
                    compression_rows.append({"grouping": grouping, "group": gname, "config": cfg, "metric": metric,
                                             "n_paired": len(keep), "capture_mean": float(b.mean()) if len(b) else math.nan,
                                             "sim_mean": float(a.mean()) if len(a) else math.nan,
                                             "delta_sim_minus_capture": m, "ci_lo": lo, "ci_hi": hi})
    write_csv(out / "compression_effect.csv", compression_rows)

    # decomposition of the simulated-channel effect (only with the resolution-matched control)
    if has_control:
        decomp = []
        pairs = (("total channel (sim - capture)", "sim_whatsapp_2026", "capture_only"),
                 ("downscale only (control - capture)", CONTROL, "capture_only"),
                 ("JPEG compression only (sim - control)", "sim_whatsapp_2026", CONTROL))
        for grouping, key in GROUPINGS.items():
            buckets = {}
            for i in ids:
                buckets.setdefault(key(meta[i]), []).append(i)
            for gname, subset in sorted(buckets.items()):
                for cfg in CONFIGS_WITH_BASELINE:
                    for label, c1, c2 in pairs:
                        for metric, store in (("cer", cer), ("wer", wer)):
                            keep, a1, b1 = paired(c1, cfg, c2, cfg, subset, store)
                            d = a1 - b1
                            m, lo, hi = boot(d, [docs[i] for i in keep], with_ci=(grouping != "document"))
                            decomp.append({"grouping": grouping, "group": gname, "config": cfg, "metric": metric, "effect": label,
                                           "n_paired": len(keep), "mean_difference": m, "ci_lo": lo, "ci_hi": hi})
        write_csv(out / "compression_decomposition.csv", decomp)

    # difference-in-gain: (sim cfg - sim baseline) - (capture cfg - capture baseline)
    gain_rows = []
    for cfg in CONFIGS[1:]:
        keep = [i for i in ids if all(k in cer for k in (("sim_whatsapp_2026", cfg, i), ("sim_whatsapp_2026", "baseline", i),
                                                             ("capture_only", cfg, i), ("capture_only", "baseline", i)))]
        gs = np.array([cer[("sim_whatsapp_2026", cfg, i)] - cer[("sim_whatsapp_2026", "baseline", i)] for i in keep])
        gc = np.array([cer[("capture_only", cfg, i)] - cer[("capture_only", "baseline", i)] for i in keep])
        m, lo, hi = boot(gs - gc, [docs[i] for i in keep])
        gain_rows.append({"config": cfg, "n_paired": len(keep), "gain_capture_only": float(gc.mean()) if len(keep) else math.nan,
                          "gain_simulated": float(gs.mean()) if len(keep) else math.nan,
                          "difference_in_gain_sim_minus_capture": m, "ci_lo": lo, "ci_hi": hi})
    write_csv(out / "restoration_gain_by_condition.csv", gain_rows)

    # ---------------- configuration contrasts within a condition ----------------
    contrasts = [("C3", "C0"), ("C4", "C0"), ("C34", "C0"), ("C34", "C3"), ("C34", "C4"),
                 ("A1", "C0"), ("A2", "C0"), ("A3", "C0"), ("A4", "C0")]
    contrast_rows = []
    for c in CONDS:
        for x, y in contrasts:
            for metric, store in (("cer", cer), ("wer", wer)):
                keep, a, b = paired(c, x, c, y, ids, store)
                d = a - b
                m, lo, hi = boot(d, [docs[i] for i in keep])
                contrast_rows.append({"condition": c, "contrast": f"{x} - {y}", "metric": metric, "n_paired": len(keep),
                                      "mean_difference": m, "ci_lo": lo, "ci_hi": hi,
                                      "x_better": int((d < -1e-12).sum()), "y_better": int((d > 1e-12).sum())})
    write_csv(out / "config_contrasts.csv", contrast_rows)

    # ---------------- failure analysis ----------------
    failure_rows = []
    for c in CONDS:
        for cfg in CONFIGS[1:]:
            reasons: dict[str, int] = {}
            for i in ids:
                if status[(c, cfg, i)] == "pipeline_failed":
                    _, _, stage = cell(records, c, cfg, i, "cer")
                    reasons[str(stage)] = reasons.get(str(stage), 0) + 1
            for stage, n in sorted(reasons.items()):
                failure_rows.append({"condition": c, "config": cfg, "stopped_after": stage, "count": n})
    write_csv(out / "failure_stage_counts.csv", failure_rows)

    # geometry outcome (C0 chain) by condition and category: quadrilateral / fallback / failed
    geometry_rows = []
    for c in CONDS:
        by: dict[tuple[str, str], int] = {}
        for i in ids:
            rec = records[(c, "classical")].get(i)
            if not rec or rec.get("error"):
                continue
            geo = rec["variants"].get("C0", {}).get("stages", {}).get("geometry", {})
            by[(meta[i]["category"], geo.get("status", "n/a"))] = by.get((meta[i]["category"], geo.get("status", "n/a")), 0) + 1
        for (cat, st), n in sorted(by.items()):
            geometry_rows.append({"condition": c, "category": cat, "geometry_status": st, "count": n})
    write_csv(out / "geometry_outcomes.csv", geometry_rows)

    # ---------------- PSM 3 sensitivity (subset that carries both OCR configs) ----------------
    psm_rows = []
    for c in CONDS:
        for cfg in CONFIGS:
            a, b = [], []
            for i in ids:
                rec = records[(c, GROUP_OF[cfg])].get(i)
                if not rec or rec.get("error"):
                    continue
                node = rec.get("baseline") if cfg == "baseline" else rec.get("variants", {}).get(cfg, {}).get("ocr")
                if node and "psm3" in node and "psm11" in node:
                    a.append(node["psm11"]["cer"]); b.append(node["psm3"]["cer"])
            if a:
                psm_rows.append({"condition": c, "config": cfg, "n_images": len(a), "mean_cer_psm11": float(np.mean(a)),
                                 "mean_cer_psm3": float(np.mean(b))})
    write_csv(out / "psm_sensitivity.csv", psm_rows)

    # ---------------- resolution audit & runtime ----------------
    audit = {"resized_nojpeg_control": {"records": 0, "resized": 0, "long_edge_over_1600": 0, "jpeg_metadata_supplied": 0},
             "capture_only": {"records": 0, "resized": 0, "shape_not_native": 0},
             "sim_whatsapp_2026": {"records": 0, "resized": 0, "long_edge_over_1600": 0, "size_mismatch_vs_simulator": 0,
                                   "luminance_table_mismatch": 0}}
    runtime: dict[str, list[float]] = {}
    for (c, g), items in records.items():
        for i, rec in items.items():
            if rec.get("error") or "input" not in rec:
                continue
            a = audit[c]
            a["records"] += 1
            info = rec["input"]
            a["resized"] += bool(info.get("resized"))
            h, w = info["processed_shape"][:2]
            nh, nw = info["native_shape"][:2]
            if c == "capture_only" and (sorted((h, w)) != sorted((nh, nw))):
                a["shape_not_native"] += 1
            if c == CONTROL:
                a["long_edge_over_1600"] += max(h, w) > 1600
                a["jpeg_metadata_supplied"] += bool(info.get("jpeg_metadata_supplied"))
            if c == "sim_whatsapp_2026":
                sim = rec.get("simulation") or {}
                a["long_edge_over_1600"] += max(h, w) > 1600
                a["size_mismatch_vs_simulator"] += not sim.get("size_matches_expected", False)
                a["luminance_table_mismatch"] += not sim.get("luminance_table_matches_preset", False)
            runtime.setdefault(f"{c}:{g}:total_item_seconds", []).append(rec["total_seconds"])
            for name, var in rec.get("variants", {}).items():
                for stage, st in var["stages"].items():
                    runtime.setdefault(f"{c}:{name}:{stage}_ms", []).append(st["runtime_ms"])
    (out / "resolution_audit.json").write_text(json.dumps(audit, indent=1), encoding="utf-8")
    write_csv(out / "runtime_profile.csv", [{"key": k, "n": len(v), "mean": float(np.mean(v)), "median": float(np.median(v)),
                                             "p95": float(np.percentile(v, 95)), "max": float(np.max(v))} for k, v in sorted(runtime.items())])

    # ---------------- simulation fidelity (aligned reference: resized capture, no JPEG) ----------------
    fid_rows, fid_checks = [], {"sidecars": 0}
    if args.sim_root:
        folder = args.sim_root / "whatsapp_2026"
        for i in ids:
            f = folder / f"{i}.sim.json"
            if f.is_file():
                s = json.loads(f.read_text(encoding="utf-8"))
                fid_checks["sidecars"] += 1
                fid_rows.append({"image_id": i, "phone": meta[i]["phone_model"], "category": meta[i]["category"],
                                 "blur_kind": meta[i]["blur_kind"], "source_wh": "x".join(map(str, s["source_size_wh"])),
                                 "simulated_wh": "x".join(map(str, s["simulated_size_wh"])), "file_bytes": s["file_bytes"],
                                 "psnr_db": s["psnr_vs_resized_capture_db"], "ssim_gray": s["ssim_gray_vs_resized_capture"],
                                 "table_ok": s["luminance_table_matches_preset"] and s["chroma_table_matches_preset"],
                                 "size_ok": s["size_matches_expected"], "sampling_code": s["pillow_sampling_code"],
                                 "exif_present": s["exif_present"], "progressive": s["progressive"]})
    write_csv(out / "simulation_fidelity.csv", fid_rows)

    # ---------------- comparison with the preliminary 2048 px records ----------------
    prelim_rows = []
    if args.preliminary_dir:
        folder = args.preliminary_dir / "records"
        pre = {}
        for path in folder.glob("*.json"):
            d = json.loads(path.read_text(encoding="utf-8"))
            if not d.get("error") and "C0" in d.get("variants", {}):
                pre[d["image_id"]] = d
        both = [i for i in pre if (("capture_only", "baseline", i) in cer) and (("capture_only", "C0", i) in cer)
                and pre[i]["variants"]["C0"].get("succeeded") and "ocr" in pre[i]["variants"]["C0"]]
        for name, getter_pre, getter_new in (
            ("baseline", lambda i: pre[i]["baseline"]["psm11"]["cer"], lambda i: cer[("capture_only", "baseline", i)]),
            ("C0", lambda i: pre[i]["variants"]["C0"]["ocr"]["psm11"]["cer"], lambda i: cer[("capture_only", "C0", i)]),
        ):
            a = np.array([getter_new(i) for i in both]); b = np.array([getter_pre(i) for i in both])
            m, lo, hi = boot(a - b, [docs[i] for i in both])
            prelim_rows.append({"quantity": f"{name} CER (native minus 2048px)", "n_images": len(both),
                                "native_mean": float(a.mean()) if len(a) else math.nan,
                                "prelim_2048_mean": float(b.mean()) if len(b) else math.nan,
                                "mean_difference": m, "ci_lo": lo, "ci_hi": hi})
        pre_fail = sum(1 for i in pre if not pre[i]["variants"]["C0"].get("succeeded"))
        prelim_rows.append({"quantity": "C0 pipeline failures in preliminary records", "n_images": len(pre),
                            "native_mean": "", "prelim_2048_mean": pre_fail})
    write_csv(out / "comparison_with_preliminary_2048px.csv", prelim_rows)

    # ---------------- headline JSON ----------------
    summary = {
        "manifest_images": len(ids),
        "coverage": coverage,
        "overall_vs_baseline": [{k: fmt(v) for k, v in r.items()} for r in overall_rows],
        "restoration_gain_by_condition": [{k: fmt(v) for k, v in r.items()} for r in gain_rows],
        "resolution_audit": audit,
        "simulation_sidecars_found": fid_checks["sidecars"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(f"Aggregated {sum(len(v) for v in records.values())} records -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

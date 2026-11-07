#!/usr/bin/env python3
"""Figures and visual comparisons for the SmartDoc-QA experiment matrix.

Consumes the CSVs written by ``scripts/14_aggregate_smartdoc_matrix.py`` and the images saved by
``scripts/12_run_smartdoc_matrix.py`` for the selected example ids.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

CONDITIONS = ("capture_only", "sim_whatsapp_2026")
LABEL = {"capture_only": "Capture-only (native)", "sim_whatsapp_2026": "Simulated WhatsApp transmission"}
CONFIGS = ["C0", "C3", "C4", "C34", "A1", "A2", "A3", "A4"]
COLOR = {"capture_only": "#2b6cb0", "sim_whatsapp_2026": "#c05621"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})


def read(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def num(x: str) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def coverage_fig(agg: Path, out: Path) -> None:
    rows = read(agg / "coverage.csv")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    labels, ok, fail, other = [], [], [], []
    for c in CONDITIONS:
        for cfg in ["baseline", *CONFIGS]:
            r = next(x for x in rows if x["condition"] == c and x["config"] == cfg)
            total = float(r["manifest_images"])
            labels.append(f"{cfg}\n{'cap' if c == 'capture_only' else 'sim'}")
            ok.append(100 * float(r["ok"]) / total)
            fail.append(100 * float(r["pipeline_failed"]) / total)
            other.append(100 * (float(r["ocr_error"]) + float(r["record_error"]) + float(r["not_attempted"])) / total)
    x = np.arange(len(labels))
    ax.bar(x, ok, color="#38a169", label="succeeded + scored")
    ax.bar(x, fail, bottom=ok, color="#e53e3e", label="pipeline failure")
    ax.bar(x, other, bottom=np.array(ok) + np.array(fail), color="#a0aec0", label="OCR error / not completed")
    ax.set_xticks(x, labels, fontsize=6.5)
    ax.set_ylabel("% of 4,260 images")
    ax.set_ylim(0, 100)
    ax.legend(ncol=3, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig01_coverage.png")
    plt.close(fig)


def forest_fig(agg: Path, out: Path) -> None:
    rows = read(agg / "overall_vs_baseline.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, metric in zip(axes, ("cer", "wer")):
        for k, c in enumerate(CONDITIONS):
            y, d, lo, hi = [], [], [], []
            for j, cfg in enumerate(CONFIGS):
                r = next((x for x in rows if x["condition"] == c and x["config"] == cfg), None)
                if r is None or not r[f"delta_{metric}"]:
                    continue
                y.append(j + (k - 0.5) * 0.3)
                d.append(num(r[f"delta_{metric}"]))
                lo.append(num(r[f"delta_{metric}"]) - num(r[f"delta_{metric}_ci_lo"]))
                hi.append(num(r[f"delta_{metric}_ci_hi"]) - num(r[f"delta_{metric}"]))
            ax.errorbar(d, y, xerr=[lo, hi], fmt="o", color=COLOR[c], capsize=2, label=LABEL[c])
        ax.axvline(0, color="k", lw=0.6)
        ax.set_yticks(range(len(CONFIGS)), CONFIGS)
        ax.invert_yaxis()
        ax.set_xlabel(f"mean paired Δ{metric.upper()} vs same-condition baseline (negative = better)")
        ax.grid(axis="x", lw=0.3)
    axes[0].legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig02_delta_vs_baseline.png")
    plt.close(fig)


def box_fig(agg: Path, out: Path) -> None:
    rows = read(agg / "per_image_long.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, c in zip(axes, CONDITIONS):
        data, names = [], []
        for cfg in ["baseline", *CONFIGS]:
            v = [num(r["cer_psm11"]) for r in rows if r["condition"] == c and r["config"] == cfg and r["status"] == "ok"]
            data.append(v)
            names.append(f"{cfg}\n(n={len(v)})")
        ax.boxplot(data, tick_labels=names, showfliers=False, medianprops={"color": COLOR[c]})
        ax.set_title(LABEL[c], fontsize=9)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.set_ylabel("CER (PSM 11)")
    fig.tight_layout()
    fig.savefig(out / "fig03_cer_distribution.png")
    plt.close(fig)


def heatmap_figs(agg: Path, out: Path) -> None:
    for grouping, fname in (("category", "fig04_heatmap_category.png"), ("blur_kind", "fig05_heatmap_blur.png"),
                            ("light", "fig06_heatmap_light.png"), ("viewing_geometry", "fig07_heatmap_geometry.png")):
        rows = read(agg / f"by_{grouping}.csv")
        groups = sorted({r["group"] for r in rows})
        fig, axes = plt.subplots(1, 2, figsize=(10, 0.55 * len(groups) + 1.6), sharey=True)
        for ax, c in zip(axes, CONDITIONS):
            m = np.full((len(groups), len(CONFIGS)), np.nan)
            for i, g in enumerate(groups):
                for j, cfg in enumerate(CONFIGS):
                    r = next((x for x in rows if x["group"] == g and x["config"] == cfg and x["condition"] == c), None)
                    if r:
                        m[i, j] = num(r["delta_cer"])
            im = ax.imshow(m, cmap="RdYlGn_r", vmin=-0.3, vmax=0.3, aspect="auto")
            ax.set_xticks(range(len(CONFIGS)), CONFIGS)
            ax.set_yticks(range(len(groups)), groups)
            ax.set_title(LABEL[c], fontsize=9)
            for i in range(m.shape[0]):
                for j in range(m.shape[1]):
                    if not np.isnan(m[i, j]):
                        ax.text(j, i, f"{m[i, j]:+.2f}", ha="center", va="center", fontsize=6)
        fig.colorbar(im, ax=axes, shrink=0.8, label="mean paired ΔCER vs baseline")
        fig.savefig(out / fname, bbox_inches="tight")
        plt.close(fig)


def compression_fig(agg: Path, out: Path) -> None:
    rows = read(agg / "compression_effect.csv")
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.2))
    for ax, grouping in zip(axes, ("category", "blur_kind", "light", "viewing_geometry")):
        sub = [r for r in rows if r["grouping"] == grouping and r["config"] == "baseline" and r["metric"] == "cer"]
        names = [r["group"] for r in sub]
        d = [num(r["delta_sim_minus_capture"]) for r in sub]
        lo = [num(r["delta_sim_minus_capture"]) - num(r["ci_lo"]) for r in sub]
        hi = [num(r["ci_hi"]) - num(r["delta_sim_minus_capture"]) for r in sub]
        ax.bar(range(len(sub)), d, yerr=[lo, hi], capsize=2, color="#805ad5")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(range(len(sub)), names, rotation=30, ha="right", fontsize=7)
        ax.set_title(f"by {grouping}", fontsize=8)
    axes[0].set_ylabel("ΔCER of unrestored input\n(simulated − capture-only)")
    fig.tight_layout()
    fig.savefig(out / "fig08_compression_effect_on_baseline.png")
    plt.close(fig)


def decomposition_fig(agg: Path, out: Path) -> None:
    rows = read(agg / "compression_decomposition.csv")
    rows = [r for r in rows if r["grouping"] == "overall" and r["metric"] == "cer"]
    if not rows:
        return
    effects = [("total channel (sim - capture)", "#805ad5", "total channel (simulated − capture-only)"),
               ("downscale only (control - capture)", "#38a169", "downscale only (control − capture-only)"),
               ("JPEG compression only (sim - control)", "#dd6b20", "JPEG compression only (simulated − control)")]
    cfgs = ["baseline", *CONFIGS]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for k, (key, color, label) in enumerate(effects):
        vals, lo, hi = [], [], []
        for cfg in cfgs:
            r = next((x for x in rows if x["config"] == cfg and x["effect"] == key), None)
            v = num(r["mean_difference"]) if r else float("nan")
            vals.append(v)
            lo.append(v - num(r["ci_lo"]) if r and r["ci_lo"] else 0)
            hi.append(num(r["ci_hi"]) - v if r and r["ci_hi"] else 0)
        ax.bar(np.arange(len(cfgs)) + (k - 1) * 0.27, vals, 0.27, yerr=[lo, hi], capsize=1.5, color=color, label=label)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(range(len(cfgs)), cfgs)
    ax.set_ylabel("paired ΔCER (negative = lower error)")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(out / "fig10_compression_decomposition.png")
    plt.close(fig)


def fidelity_fig(agg: Path, out: Path) -> None:
    rows = read(agg / "simulation_fidelity.csv")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 3))
    for ax, key, label in zip(axes, ("psnr_db", "ssim_gray"), ("PSNR (dB)", "SSIM (grey)")):
        for phone in sorted({r["phone"] for r in rows}):
            ax.hist([num(r[key]) for r in rows if r["phone"] == phone], bins=40, alpha=0.6, label=phone)
        ax.set_xlabel(f"{label} vs same capture resized without JPEG")
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig09_simulation_fidelity.png")
    plt.close(fig)


def load_gray(path: Path, width: int) -> Image.Image | None:
    if not path.is_file():
        return None
    im = Image.open(path).convert("L" if "final" in path.name and "A4" not in path.name else "RGB")
    return im.resize((width, max(1, round(im.height * width / im.width))), Image.Resampling.LANCZOS)


def examples_fig(results: Path, ids: list[str], out: Path, meta: dict[str, dict[str, str]]) -> list[str]:
    made = []
    cols = ["input_baseline", "C0_final", "C3_final", "C4_final", "C34_final", "A1_final", "A2_final", "A3_final", "A4_final"]
    for image_id in ids:
        tiles = []
        for c in CONDITIONS:
            folder = results / "artefacts" / c / image_id
            row = [load_gray(folder / f"{name}.png", 260) for name in cols]
            tiles.append(row)
        if not any(t for row in tiles for t in row):
            continue
        fig, axes = plt.subplots(2, len(cols), figsize=(2.1 * len(cols), 6.0))
        for r, c in enumerate(CONDITIONS):
            for k, name in enumerate(cols):
                ax = axes[r][k]
                ax.axis("off")
                im = tiles[r][k]
                if im is None:
                    ax.text(0.5, 0.5, "not saved /\npipeline failed", ha="center", va="center", fontsize=7)
                else:
                    ax.imshow(im, cmap="gray" if im.mode == "L" else None)
                if r == 0:
                    ax.set_title(name.replace("_final", "").replace("input_baseline", "baseline"), fontsize=8)
            axes[r][0].text(-0.05, 0.5, "capture" if c == "capture_only" else "simulated", rotation=90,
                            transform=axes[r][0].transAxes, ha="right", va="center", fontsize=8)
        m = meta.get(image_id, {})
        fig.suptitle(f"{image_id}  |  {m.get('category', '')}  |  {m.get('distortion_family', '')}  L{m.get('light', '')}",
                     fontsize=8)
        fig.tight_layout()
        path = out / f"example_{image_id}.png"
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        made.append(path.name)
    return made


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agg-dir", type=Path, required=True)
    p.add_argument("--results-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--example-ids", type=Path, help="JSON list/selection.json of ids to draw")
    p.add_argument("--manifest", type=Path, default=Path("data/manifests/smartdoc_qa.csv"))
    a = p.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    coverage_fig(a.agg_dir, a.out_dir)
    forest_fig(a.agg_dir, a.out_dir)
    box_fig(a.agg_dir, a.out_dir)
    heatmap_figs(a.agg_dir, a.out_dir)
    compression_fig(a.agg_dir, a.out_dir)
    fidelity_fig(a.agg_dir, a.out_dir)
    decomposition_fig(a.agg_dir, a.out_dir)
    made = []
    if a.example_ids:
        data = json.loads(a.example_ids.read_text(encoding="utf-8"))
        ids = data["image_ids"] if isinstance(data, dict) else data
        meta = {r["image_id"]: r for r in read(a.manifest)}
        made = examples_fig(a.results_dir, ids, a.out_dir, meta)
    print("figures written to", a.out_dir, "examples:", len(made))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from src.dataset.channel_simulator import PRESETS, WHATSAPP_2026_TABLE
from src.evaluation import smartdoc_matrix as matrix
from src.pipeline.runner import STANDARD_VARIANTS

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "data/fixtures/sample_01"
HAVE_TESSERACT = shutil.which("tesseract") is not None


def _capture(path: Path, size=(3264, 2448)):
    """A large, textured JPEG that behaves like a phone capture."""
    rng = np.random.default_rng(0)
    base = rng.integers(150, 230, size=(size[1] // 8, size[0] // 8, 3), dtype=np.uint8)
    image = Image.fromarray(base).resize(size, Image.Resampling.BICUBIC)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="JPEG", quality=92)
    return path


def test_group_definitions_match_repository_variants():
    # The matrix groups must cover exactly the standard variants, once each.
    # (the exploratory group re-uses standard variants and adds A24; it is outside the required matrix)
    flat = [v for name, variants in matrix.GROUPS.items() if name != "explore" for v in variants]
    assert sorted(flat) == sorted(set(STANDARD_VARIANTS) - set())
    assert len(flat) == len(set(flat))
    assert set(matrix.GROUPS["explore"]) <= set(matrix.ALL_VARIANTS)


def test_condition_b_uses_the_project_simulator_and_records_its_effects(tmp_path):
    source = _capture(tmp_path / "cap.jpg")
    out = tmp_path / "sim" / "whatsapp_2026" / "cap.jpg"
    info = matrix.ensure_simulated(source, out, "whatsapp_2026")
    config = PRESETS["whatsapp_2026"]
    with Image.open(out) as sim:
        assert max(sim.size) == config.max_long_edge == 1600
        assert sim.size == (1600, 1200)  # 3264x2448 scaled; the halving rule does not apply (1632 > 1600)
        assert [int(v) for v in sim.quantization[0]] == list(WHATSAPP_2026_TABLE)
        assert [int(v) for v in sim.quantization[1]] == list(WHATSAPP_2026_TABLE)
        assert not sim.getexif()
    assert info["luminance_table_matches_preset"] and info["chroma_table_matches_preset"]
    assert info["size_matches_expected"] and info["pillow_sampling_code"] == 2  # 4:2:0
    assert 25 < info["psnr_vs_resized_capture_db"] < 60 and 0 < info["ssim_gray_vs_resized_capture"] <= 1
    # deterministic + idempotent: reuse returns the stored record and leaves the file untouched
    before = out.read_bytes()
    assert matrix.ensure_simulated(source, out, "whatsapp_2026") == info
    assert out.read_bytes() == before
    # the dataset file was not modified (only read)
    assert source.read_bytes() == (tmp_path / "cap.jpg").read_bytes()


def test_simulator_scale_rule_mirrors_the_halving_behaviour():
    config = PRESETS["whatsapp_2026"]
    assert matrix.simulator_scale(4128, 3096, config) == pytest.approx(1600 / 4128)
    assert matrix.simulator_scale(2400, 1800, config) == pytest.approx(1600 / 2400)  # half = 1200 < 1280: no halving
    assert matrix.simulator_scale(3000, 2000, config) == 0.5  # halved long edge 1500 in [1280, 1600]
    assert matrix.simulator_scale(1200, 900, config) > 1.0  # never reached: the simulator only downscales


@pytest.mark.skipif(not HAVE_TESSERACT, reason="Tesseract is required")
def test_classical_group_end_to_end_both_conditions_native_resolution(tmp_path):
    root = tmp_path / "Dataset SmartDoc-QA"
    (root / "Ground_truth").mkdir(parents=True)
    (root / "Ground_truth" / "page_1.txt").write_bytes(b"\xef\xbb\xbf" + (FIXTURE / "transcript.txt").read_bytes())
    name = "S_Img_Android_D1_L1_r35_a0_b0"
    capture = root / "Captured_Images/Samsung_phone/Images" / f"{name}.jpg"
    capture.parent.mkdir(parents=True)
    (root / "Captured_Images/Nokia_phone/Images").mkdir(parents=True)  # scan requires both phone folders
    # portrait fixture rotated a quarter turn, as the dataset's captures are
    page = Image.open(FIXTURE / "original.jpg").convert("RGB").rotate(90, expand=True)
    page.save(capture, format="JPEG", quality=92)
    from src.dataset.smartdoc_qa import scan_captures

    (row,) = [r.to_row() for r in scan_captures(root)]
    outputs = {}
    for condition in matrix.CONDITIONS:
        task = {
            "row": row, "condition": condition, "group": "classical", "variants": list(matrix.GROUPS["classical"]),
            "score_baseline": True, "dataset_root": str(root), "sim_root": str(tmp_path / "sim"),
            "output_dir": str(tmp_path / "out"), "pipeline_config": str(ROOT / "configs/c0.yaml"),
            "models_config": None, "base_dir": str(ROOT), "max_long_edge": 0,
            "ocr_configs": {"psm11": str(ROOT / "configs/ocr.yaml"), "psm3": str(ROOT / "configs/smartdoc_ocr_psm3.yaml")},
            "primary_ocr": "psm11", "sensitivity_ids": {row["image_id"]}, "save_image_ids": {row["image_id"]},
            "overwrite": False,
        }
        record = matrix.process_item(task)
        assert record["error"] is None, record.get("traceback")
        outputs[condition] = record
        assert set(record["variants"]) == set(matrix.GROUPS["classical"])  # every configuration present
        assert record["baseline"]["psm11"]["reference_chars"] > 0
        assert "psm3" in record["baseline"]  # sensitivity subset gets the second OCR configuration
        # records are stored per condition and group
        assert matrix.record_path(tmp_path / "out", condition, "classical", row["image_id"]).is_file()
        # a second call resumes from the stored record instead of recomputing
        assert matrix.process_item(task).get("resumed") is True

    capture_only, simulated = outputs["capture_only"], outputs["sim_whatsapp_2026"]
    assert capture_only["input"]["resized"] is False  # no silent downscale
    assert capture_only["input"]["processed_shape"][:2] == [capture_only["input"]["native_shape"][1],
                                                            capture_only["input"]["native_shape"][0]]
    assert capture_only["simulation"] is None
    assert simulated["simulation"]["luminance_table_matches_preset"]
    assert simulated["input"]["jpeg_metadata_supplied"] is True
    # quantization-aware artifact repair only possible on the simulated JPEG's metadata
    assert simulated["variants"]["C0"]["stages"]["artifact_repair"]["evidence_mode"] == "quantization_aware"
    # A3 removes artifact repair; A1 removes geometry: configurations are not C0 in disguise
    assert simulated["variants"]["A3"]["stages"]["artifact_repair"]["method"] == "none"
    assert simulated["variants"]["A1"]["stages"]["geometry"]["method"] == "none"
    assert simulated["variants"]["A4"]["stages"]["binarization"]["method"] == "none"


def test_aggregator_identifies_every_configuration(tmp_path):
    """Run the aggregator on synthetic records and check all 9 configs x 2 conditions appear."""
    rows = []
    import csv
    from src.dataset.smartdoc_qa import MANIFEST_COLUMNS

    results = tmp_path / "results"
    manifest = tmp_path / "m.csv"
    configs = ["C0", "C3", "C4", "C34", "A1", "A2", "A3", "A4"]
    rng = np.random.default_rng(1)
    for n in range(12):
        doc = n % 3 + 1
        image_id = f"samsung__img{n}"
        rows.append({
            "image_id": image_id, "phone": "Samsung_phone", "phone_model": "Samsung Galaxy S4", "document_id": str(doc),
            "category": "modern_document", "language": "eng", "distortion_mode": "M", "light": "2", "distance_cm": "35",
            "angle_a": "0", "angle_b": "0", "blur_kind": "none", "blur_level": "", "distortion_type": "x",
            "distortion_family": "multi_no_blur", "image_path": "a", "transcript_path": "b", "original_document_path": "",
            "width": "10", "height": "10", "exif_orientation": "1", "file_size_bytes": "1"})
        for condition in matrix.CONDITIONS:
            base = float(rng.uniform(0.3, 0.8))
            ocr = lambda v: {"psm11": {"cer": v, "wer": v, "ocr_runtime_ms": 1.0}}
            classical = {"image_id": image_id, "condition": condition, "group": "classical", "error": None,
                         "total_seconds": 1.0, "input": {"resized": False, "processed_shape": [10, 10, 3], "native_shape": [10, 10, 3]},
                         "simulation": None if condition == "capture_only" else {
                             "size_matches_expected": True, "luminance_table_matches_preset": True},
                         "baseline": ocr(base), "variants": {}}
            learned = {"image_id": image_id, "condition": condition, "group": "learned", "error": None, "total_seconds": 1.0,
                       "input": classical["input"], "simulation": classical["simulation"], "variants": {}}
            for k, cfg in enumerate(configs):
                target = classical if cfg in ("C0", "A1", "A2", "A3", "A4") else learned
                fail = (cfg == "A1" and n % 4 == 0)
                target["variants"][cfg] = {"succeeded": not fail, "failure_reason": "x" if fail else None,
                                           "stopped_after": "geometry" if fail else None,
                                           "stages": {"geometry": {"status": "failed" if fail else "success", "runtime_ms": 1.0}},
                                           "pipeline_runtime_ms": 1.0}
                if not fail:
                    target["variants"][cfg]["ocr"] = ocr(max(0.0, base - 0.05 * (k + 1) / 8))
            for rec in (classical, learned):
                path = results / "records" / condition / rec["group"] / f"{image_id}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(rec), encoding="utf-8")
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    out = tmp_path / "agg"
    run = subprocess.run([sys.executable, str(ROOT / "scripts/14_aggregate_smartdoc_matrix.py"), "--results-dir", str(results),
                          "--manifest", str(manifest), "--out-dir", str(out)], capture_output=True, text=True, cwd=ROOT)
    assert run.returncode == 0, run.stderr
    import csv as csv_module

    coverage = list(csv_module.DictReader((out / "coverage.csv").open()))
    assert {(r["condition"], r["config"]) for r in coverage} == {(c, k) for c in matrix.CONDITIONS
                                                                 for k in ["baseline", *configs]}
    a1 = [r for r in coverage if r["config"] == "A1" and r["condition"] == "capture_only"][0]
    assert a1["pipeline_failed"] == "3" and a1["ok"] == "9" and a1["not_attempted"] == "0"
    overall = list(csv_module.DictReader((out / "overall_vs_baseline.csv").open()))
    assert len(overall) == 16  # 8 configurations x 2 conditions
    for name in ("by_category.csv", "by_document.csv", "compression_effect.csv", "config_contrasts.csv",
                 "restoration_gain_by_condition.csv", "failure_stage_counts.csv"):
        assert (out / name).stat().st_size > 0, name


def test_disabling_display_rendering_leaves_binary_output_identical():
    """Execution optimisation: the display-only smooth rendering must not change the binary image."""
    from src.pipeline.c0_configuration import load_c0_config
    from src.stages.binarization import process_binarization

    full = load_c0_config(ROOT / "configs/c0.yaml")
    lean = load_c0_config(ROOT / "configs/execution/c0_no_display_render.yaml")
    assert full.binarization.smooth_rendering.enabled and not lean.binarization.smooth_rendering.enabled
    # every other frozen value is untouched
    from dataclasses import asdict

    a, b = asdict(full), asdict(lean)
    a["binarization"].pop("smooth_rendering"), b["binarization"].pop("smooth_rendering")
    a.pop("purpose"), b.pop("purpose")
    assert a == b
    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, size=(120, 200, 3), dtype=np.uint8)
    r1, r2 = process_binarization(image, full.binarization), process_binarization(image, lean.binarization)
    assert np.array_equal(r1.image, r2.image)
    assert "smooth_rendering" in r1.diagnostic_images and "smooth_rendering" not in r2.diagnostic_images


def test_retry_errors_recomputes_only_error_records(tmp_path):
    row = {"image_id": "x__img", "transcript_path": "missing.txt", "image_path": "missing.jpg"}
    task = {"row": row, "condition": "capture_only", "group": "classical", "variants": ["C0"], "score_baseline": True,
            "dataset_root": str(tmp_path), "sim_root": str(tmp_path), "output_dir": str(tmp_path / "o"),
            "pipeline_config": str(ROOT / "configs/c0.yaml"), "models_config": None, "base_dir": str(ROOT),
            "max_long_edge": 0, "ocr_configs": {"psm11": str(ROOT / "configs/ocr.yaml")}, "primary_ocr": "psm11",
            "sensitivity_ids": set(), "save_image_ids": set(), "overwrite": False}
    first = matrix.process_item(task)
    assert first["error"] and not first.get("resumed")  # the dataset is missing: the failure is recorded, not raised
    assert matrix.process_item(task).get("resumed") is True  # an error record is kept by default
    again = matrix.process_item(task | {"retry_errors": True})
    assert again["error"] and not again.get("resumed")  # but recomputed on request


def test_resized_control_matches_simulator_geometry_without_jpeg(tmp_path):
    source = _capture(tmp_path / "cap.jpg")
    image, metadata, info = matrix.prepare_resized_control(source, "whatsapp_2026")
    # same size as the simulated JPEG (rotated by the dataset convention), but never JPEG-encoded
    simulated = matrix.ensure_simulated(source, tmp_path / "sim" / "whatsapp_2026" / "cap.jpg", "whatsapp_2026")
    assert [image.shape[1], image.shape[0]] == simulated["simulated_size_wh"][::-1]
    assert metadata is None and info["jpeg_metadata_supplied"] is False and info["resized"] is True
    assert info["simulator_scale"] == pytest.approx(1600 / 3264)

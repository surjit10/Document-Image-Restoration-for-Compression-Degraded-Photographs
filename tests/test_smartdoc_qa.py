from pathlib import Path
import random

import numpy as np
from PIL import Image
import pytest

from src.dataset.smartdoc_qa import (
    CAPTURE_EXIF_ORIENTATION,
    SmartDocError,
    category_of,
    classify_distortion,
    decode_transcript,
    load_transcript,
    parse_image_name,
    read_manifest,
    scan_captures,
    write_manifest,
)
from src.evaluation.metrics import character_error_rate, word_error_rate
from src.evaluation.smartdoc_experiment import (
    edit_distance,
    error_rates,
    prepare_capture,
    select_stratified_subset,
)
from src.evaluation.text_normalization import TextNormalizationPolicy
from src.evaluation.edit_distance import levenshtein_distance

POLICY = TextNormalizationPolicy("NFC", True, True, True)


def _write_jpeg(path: Path, size=(64, 48), exif_orientation=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(np.full((size[1], size[0], 3), 200, dtype=np.uint8))
    exif = Image.Exif()
    if exif_orientation is not None:
        exif[274] = exif_orientation
    image.save(path, format="JPEG", exif=exif)


def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "Dataset SmartDoc-QA"
    names = {
        "Samsung_phone": ["S_Img_Android_D1_L1_r35_a0_b0", "M_Img_Android_D12_L3_r35_a-10_b5_Ob2",
                          "S_Img_Android_D25_L2_r35_a0_b0_Mb1"],
        "Nokia_phone": ["M_Img_WP_D1_L2_r35_a5_b10_Mb2"],
    }
    for folder, stems in names.items():
        for stem in stems:
            _write_jpeg(root / "Captured_Images" / folder / "Images" / f"{stem}.jpg")
    for number in (1, 12, 25):
        path = root / "Ground_truth" / f"page_{number}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\xef\xbb\xbfHello\r\nworld " + str(number).encode())
    (root / "Original_documents").mkdir()
    (root / "Original_documents" / "page_1.pdf").write_bytes(b"%PDF")
    return root


def test_parse_image_name_decodes_all_fields():
    fields = parse_image_name("M_Img_WP_D10_L2_r35_a-10_b-5_Ob820")
    assert fields == {
        "mode": "M", "os": "WP", "document_id": 10, "light": 2, "distance_cm": 35,
        "angle_a": -10, "angle_b": -5, "blur_kind": "out_of_focus", "blur_level": "820",
    }
    assert parse_image_name("S_Img_Android_D1_L1_r35_a0_b0")["blur_kind"] == "none"
    assert parse_image_name("S_Img_Android_D1_L1_r35_a0_b0_Mb1")["blur_kind"] == "motion"


@pytest.mark.parametrize("stem", [
    "X_Img_WP_D1_L1_r35_a0_b0", "S_Img_WP_D31_L1_r35_a0_b0", "S_Img_WP_D1_L1_r35_a0",
    "S_Img_WP_D1_L1_r35_a0_b0_Zz1", "S_Img_iOS_D1_L1_r35_a0_b0",
])
def test_parse_image_name_rejects_unexpected_names(stem):
    with pytest.raises(SmartDocError):
        parse_image_name(stem)


def test_category_boundaries():
    assert category_of(1) == category_of(10) == "modern_document"
    assert category_of(11) == category_of(20) == "old_administrative_letter"
    assert category_of(21) == category_of(30) == "receipt"
    with pytest.raises(SmartDocError):
        category_of(31)


def test_distortion_family_keeps_dataset_labels():
    assert classify_distortion("S", 3, 0, 0, "none")[1] == "single_light_only"
    assert classify_distortion("S", 2, 0, 0, "motion")[1] == "single_motion_blur"
    assert classify_distortion("M", 2, 0, 0, "none")[1] == "multi_no_blur"
    assert classify_distortion("M", 4, -5, 10, "out_of_focus")[1] == "multi_out_of_focus_blur"
    assert classify_distortion("M", 4, -5, 10, "none")[0] == "M|L4|tilted|none"


def test_transcript_bom_is_removed_and_text_otherwise_untouched():
    assert decode_transcript(b"\xef\xbb\xbfab\r\ncd") == "ab\r\ncd"
    assert decode_transcript(b"ab") == "ab"


def test_scan_manifest_roundtrip_and_mapping(tmp_path):
    root = _tree(tmp_path)
    records = scan_captures(tmp_path)  # accepts the parent folder too
    assert len(records) == 4
    by_id = {r.image_id: r for r in records}
    receipt = by_id["samsung__S_Img_Android_D25_L2_r35_a0_b0_Mb1"]
    assert receipt.category == "receipt" and receipt.language == "fra"
    assert receipt.transcript_path == "Ground_truth/page_25.txt"
    assert receipt.original_document_path == ""  # no original for D25 in this tree: not invented
    assert by_id["nokia__M_Img_WP_D1_L2_r35_a5_b10_Mb2"].phone == "Nokia_phone"
    assert load_transcript(root, receipt) == "Hello\r\nworld 25"
    manifest = tmp_path / "m.csv"
    assert write_manifest(records, manifest) == 4
    assert {row["image_id"] for row in read_manifest(manifest)} == set(by_id)


def test_scan_fails_on_missing_transcription(tmp_path):
    root = _tree(tmp_path)
    (root / "Ground_truth" / "page_12.txt").unlink()
    with pytest.raises(SmartDocError, match="missing transcription"):
        scan_captures(root)


def test_scan_fails_when_name_disagrees_with_phone_folder(tmp_path):
    root = _tree(tmp_path)
    _write_jpeg(root / "Captured_Images" / "Nokia_phone" / "Images" / "S_Img_Android_D1_L1_r35_a0_b0.jpg")
    with pytest.raises(SmartDocError, match="names Android"):
        scan_captures(root)


def test_edit_distance_matches_repository_dp():
    rng = random.Random(7)
    for _ in range(60):
        a = "".join(rng.choice("abc d") for _ in range(rng.randint(0, 40)))
        b = "".join(rng.choice("abc d") for _ in range(rng.randint(0, 40)))
        assert edit_distance(list(a), list(b)) == levenshtein_distance(list(a), list(b))
        assert edit_distance(a.split(), b.split()) == levenshtein_distance(a.split(), b.split())


def test_error_rates_equal_repository_cer_wer():
    reference = "The quick  brown fox\r\njumps over the lazy dog."
    predicted = "The quiek brown fax jumps ovr the lazy dog"
    result = error_rates(reference, predicted, POLICY)
    from src.evaluation.text_normalization import normalize_text

    ref, hyp = normalize_text(reference, POLICY), normalize_text(predicted, POLICY)
    assert result["cer"] == character_error_rate(ref, hyp).value
    assert result["wer"] == word_error_rate(ref, hyp).value


def test_error_rates_empty_reference_is_undefined():
    assert error_rates("  ", "abc", POLICY)["cer"] is None


def test_prepare_capture_rotates_and_updates_metadata(tmp_path):
    path = tmp_path / "a.jpg"
    _write_jpeg(path, size=(64, 48))
    image, metadata, info = prepare_capture(path, "fixed")
    assert image.shape[:2] == (64, 48)  # quarter turn swaps height and width
    assert metadata.exif_orientation == CAPTURE_EXIF_ORIENTATION
    assert info["jpeg_metadata_supplied"] is True
    image, metadata, _ = prepare_capture(path, "none")
    assert image.shape[:2] == (48, 64) and metadata.exif_orientation in (None, 1)


def test_prepare_capture_downscale_withholds_jpeg_metadata(tmp_path):
    path = tmp_path / "a.jpg"
    _write_jpeg(path, size=(400, 200))
    image, metadata, info = prepare_capture(path, "fixed", max_long_edge=100)
    assert max(image.shape[:2]) == 100
    assert metadata is None and info["resized"] is True
    image, metadata, info = prepare_capture(path, "fixed", max_long_edge=1000)  # never upscales
    assert max(image.shape[:2]) == 400 and info["resized"] is False and metadata is not None


def test_prepare_capture_refuses_to_stack_on_real_exif_rotation(tmp_path):
    path = tmp_path / "a.jpg"
    _write_jpeg(path, exif_orientation=6)
    with pytest.raises(SmartDocError, match="EXIF orientation"):
        prepare_capture(path, "fixed")


def test_subset_is_deterministic_stratified_and_never_repeats_documents():
    rows = []
    for phone in ("Samsung_phone", "Nokia_phone"):
        for doc in range(1, 31):
            for family in ("single_light_only", "multi_no_blur"):
                rows.append({
                    "image_id": f"{phone}{doc}{family}", "phone": phone, "document_id": str(doc),
                    "category": ("modern_document", "old_administrative_letter", "receipt")[(doc - 1) // 10],
                    "distortion_family": family,
                })
    first = select_stratified_subset(rows, seed=42, total=12)
    assert first == select_stratified_subset(rows, seed=42, total=12)
    assert len(first) == 12
    assert len({(r["category"], r["distortion_family"]) for r in first}) == 6  # every stratum first
    assert select_stratified_subset(rows, seed=1, total=12) != first


def test_edit_distance_falls_back_to_repository_dp(monkeypatch):
    import src.evaluation.smartdoc_experiment as experiment

    monkeypatch.setattr(experiment, "_RapidLevenshtein", None)
    assert experiment.edit_distance(list("kitten"), list("sitting")) == 3

# DIP Document Restoration

Research implementation for comparing classical and learned restoration of
compression-degraded document photographs.

## Current status

This repository is being implemented incrementally. The current increment
contains:

- the complete project directory layout;
- explicit unresolved project decisions;
- configuration loading and validation;
- shared image and stage-result contracts;
- RGB image loading and lossless PNG output;
- explicit text normalization, CER, WER, and recovery metrics;
- manifest/transcript validation and observed JPEG metadata extraction;
- file-level pair validation and observed original-to-transmitted channel comparison;
- feature-verified pair registration with overlap masks and aligned images;
- grouped, stratified development/final-test splits with leakage checks;
- per-document OCR scoring, reference comparison, aggregation, and paired bootstrap intervals;
- normalized DLT homography, inverse bilinear warping, page detection, and skew fallback;
- polarity-aware illumination-field estimation, safe normalization, and optional CLAHE;
- bounded JPEG artifact repair using quantization evidence, transformed block masks, and edge protection;
- custom Otsu and integral-image Sauvola binarization with conservative component cleanup;
- one variant runner for C0/C3/C4/C34 and ablations A1-A4 with shared-stage caching;
- a manifest experiment runner with stage contrasts, interaction term, comparison table, and masked PSNR/SSIM;
- a Streamlit demonstration app;
- a reusable C0 runner with strict configuration, stage traces, and lossless outputs;
- a fixed-configuration Tesseract comparison runner with CER, WER, recovery, runtime, and explicit failure records;
- one deterministic synthetic document pair for local smoke testing;
- an environment diagnostic command; and
- verified CPU adapters for the official FBCNN and DE-GAN checkpoints; and
- unit tests for the implemented foundation, classical, and learned-stage integration.

No dataset, model checkpoint, experimental metric, or result is fabricated.
Later phases remain unavailable until their real inputs and decisions exist.

## Environment setup

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# 2. Install dependencies (all components: classical, OCR, learned models, Streamlit)
pip install -e ".[classical,ocr,app,learned]"

# 3. System OCR dependency (Tesseract)
# On Ubuntu/Debian:
# sudo apt install tesseract-ocr tesseract-ocr-eng
# Or verify with:
python scripts/00_environment_check.py

# 4. Download and verify pretrained model weights (FBCNN & DE-GAN)
python scripts/download_models.py

# 5. Run tests to confirm full installation
pytest -q
```

Requirements can also be installed modularly:
- `requirements.txt`: foundation and test tools;
- `requirements-classical.txt`: OpenCV and scikit-image;
- `requirements-ocr.txt`: Python Tesseract wrapper;
- `requirements-app.txt`: Streamlit; and
- `requirements-learned.txt`: CPU PyTorch, torchvision, and TensorFlow.

Model checkpoint binaries are ignored by Git due to their size (>100MB). Run `python scripts/download_models.py` to automatically fetch and verify them, or refer to `models/PROVENANCE.md` for manual source links and SHA-256 digests.

## Synthetic smoke-test sample

The single sample in `data/fixtures/sample_01/` contains an original image, a
simulated compression-degraded image, and a transcript. Recreate it with:

```bash
.venv/bin/python scripts/create_sample_fixture.py
```

It is a software fixture, not a genuine messaging-platform pair, and must not
be included in reported experimental results.

Run the complete classical C0 smoke test with:

```bash
.venv/bin/python scripts/03_run_c0.py \
  --document-id SAMPLE_01 \
  --input data/fixtures/sample_01/transmitted.jpg \
  --config configs/smoke_test_c0.yaml \
  --output-dir outputs/runs/smoke_sample_01
```

`configs/smoke_test_c0.yaml` is explicitly labeled as smoke-test-only. Its
values are not frozen research parameters.

## Dataset commands

Once pairs are listed in `data/manifests/documents.csv`:

```bash
# Manifest, split leakage, and file-level pair checks
.venv/bin/python scripts/01_validate_dataset.py --check-files --aspect-ratio-tolerance <recorded value>

# Observed metadata and channel changes per document
.venv/bin/python scripts/02_extract_metadata.py

# Registration (requires configs/registration.yaml to be resolved)
.venv/bin/python scripts/04_register_pairs.py

# Grouped split (seed and every category's development count are required)
.venv/bin/python scripts/05_build_splits.py --seed <recorded seed> \
  --development-count clean_laser_print=<n> --development-count small_print=<n> ...

# Original-reference and transmission-baseline OCR (requires configs/ocr.yaml and Tesseract)
.venv/bin/python scripts/06_ocr_baselines.py

# Variants and ablations; add --ocr-config configs/ocr.yaml for CER/WER
.venv/bin/python scripts/07_run_experiment.py --config <pipeline config> \
  --models-config configs/models.yaml --variants C0 C3 C4 C34 A1 A2 A3 A4 \
  --split development --output-dir outputs/runs/<name>
```

`--models-config` is required only when C3, C4, or C34 is requested. Checkpoint
hashes are verified before loading; if a model is unavailable, the command
stops explicitly and never substitutes a classical method under a learned label.

## Demonstration app

```bash
.venv/bin/python -m streamlit run app/streamlit_app.py
```

Commands whose configuration is still `null` stop with an explicit
"unresolved" error instead of using a default.
`configs/smoke_test_registration.yaml` is smoke-test-only, like the C0 smoke
configuration.

## Synthetic OCR comparison

Run the synthetic OCR comparison after the C0 output exists:

```bash
.venv/bin/python scripts/04_run_ocr_comparison.py \
  --document-id SAMPLE_01 \
  --original data/fixtures/sample_01/original.jpg \
  --transmitted data/fixtures/sample_01/transmitted.jpg \
  --restored C0_artifact=outputs/runs/smoke_sample_01/03_artifact_repair.png \
  --restored C0_binary=outputs/runs/smoke_sample_01/04_binarization.png \
  --transcript data/fixtures/sample_01/transcript.txt \
  --config configs/smoke_test_ocr.yaml \
  --output-dir outputs/runs/smoke_sample_01/ocr
```

The OCR smoke configuration is not a frozen research choice. The language and
page-segmentation mode in `configs/ocr.yaml` intentionally remain unresolved
until they are selected using genuine development data.

## Next required human decision

Choose the primary messaging platform and record it in
`project_decisions.yaml`. Then collect the five-pair pilot described in
`reference/dataset` before channel-specific behavior is implemented.


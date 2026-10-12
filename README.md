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
python3 -m venv --system-site-packages .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/00_environment_check.py
.venv/bin/python -m pytest
```

The current environment reuses compatible scientific packages already
installed on this machine and keeps project-specific additions in `.venv`.
Run `scripts/00_environment_check.py --all` to see dependencies that remain for
future phases.

Requirements are phase-specific so an unfinished phase does not pull large or
hardware-specific packages into the environment:

- `requirements.txt`: current foundation and test tools;
- `requirements-classical.txt`: OpenCV and scikit-image;
- `requirements-ocr.txt`: the Python Tesseract wrapper;
- `requirements-app.txt`: Streamlit; and
- `requirements-learned.txt`: CPU PyTorch, torchvision, and TensorFlow.

PyTorch is separate because its correct wheel depends on whether the target
machine will use CPU or a particular CUDA build. Record that hardware decision
before installing the learned-model requirements.

The current learned-model configuration is intentionally labeled as an
integration smoke test. Checkpoint files are ignored by Git; their official
sources, commits, licenses, filenames, and SHA-256 digests are recorded in
`models/PROVENANCE.md`.

Tesseract is a system program as well as a Python dependency. The environment
check reports whether its executable is available.

On the current development machine, Tesseract 5.3.4 and English language data
are installed under the ignored `.local-tools/` directory because system-wide
installation requires administrator access. This local runtime is not committed;
other machines must install Tesseract or explicitly configure an equivalent path.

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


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
- normalized DLT homography, inverse bilinear warping, page detection, and skew fallback;
- polarity-aware illumination-field estimation, safe normalization, and optional CLAHE;
- bounded JPEG artifact repair using quantization evidence, transformed block masks, and edge protection;
- custom Otsu and integral-image Sauvola binarization with conservative component cleanup;
- a reusable C0 runner with strict configuration, stage traces, and lossless outputs;
- one deterministic synthetic document pair for local smoke testing;
- an environment diagnostic command; and
- unit tests for the implemented foundation and classical stages.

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
- `requirements-learned.txt`: PyTorch and torchvision.

PyTorch is separate because its correct wheel depends on whether the target
machine will use CPU or a particular CUDA build. Record that hardware decision
before installing the learned-model requirements.

Tesseract is a system program as well as a Python dependency. The environment
check reports whether its executable is available.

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

## Next required human decision

Choose the primary messaging platform and record it in
`project_decisions.yaml`. Then collect the five-pair pilot described in
`reference/dataset` before channel-specific behavior is implemented.


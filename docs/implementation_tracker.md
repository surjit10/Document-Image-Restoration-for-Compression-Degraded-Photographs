# Implementation Tracker

Project: Classical vs. Learned: A Stage-wise Comparison of Document Image Restoration for Compression-Degraded Photographs

Last updated: 11 October 2026

## Status meanings

| Status | Meaning |
| --- | --- |
| `COMPLETE` | Implemented, tested, and its completion evidence is recorded |
| `IN PROGRESS` | Some required work is complete, but the phase gate has not passed |
| `NOT STARTED` | No implementation work has been completed for the phase |
| `WAITING FOR INPUT` | Progress requires real data, a human decision, or an external file |

Statuses must be changed only after the listed gate has actually passed. Missing data, model checkpoints, decisions, or results must never be invented to make a phase appear complete.

## Overall progress

| Phase | Description | Status | Current evidence or blocker |
| ---: | --- | --- | --- |
| 0 | Requirements and feasibility lock | `WAITING FOR INPUT` | Proposal and blueprint reviewed; platform, devices, dataset size, OCR settings, hardware, and checkpoints remain unresolved |
| 1 | Repository and foundation | `COMPLETE` | Folder structure, packaging, `.venv`, configuration loader, image contracts, image I/O, utilities, environment check, and tests exist |
| 2 | Evaluation engine | `IN PROGRESS` | Metrics, result schema, and explicitly configured OCR wrapper are tested; real Tesseract installation and smoke test remain |
| 3 | Dataset acquisition and validation | `IN PROGRESS` | Guide, manifest/transcript validation, hashing, and observed JPEG metadata extraction exist; registration and real pilot data remain |
| 4 | Classical geometry correction | `IN PROGRESS` | Detection, custom rectification, skew fallback, and OpenCV comparisons pass synthetic tests; real pilot inspection remains |
| 5 | Classical illumination correction | `COMPLETE` | Polarity, bounded text-scale/fixed background estimation, safe normalization, optional CLAHE, diagnostics, and fallback behavior pass tests |
| 6 | Classical JPEG artifact repair | `COMPLETE` | Component-aware severity, transformed block masks, edge-preserving candidate filtering, bounded blending, edge protection, fixed baseline, and metadata-free fallback pass tests |
| 7 | Classical binarization | `COMPLETE` | Custom Otsu/Sauvola, conservative cleanup, reference comparisons, and reusable C0 fixture runs pass |
| 8 | Pretrained model integration | `WAITING FOR INPUT` | CPU/CUDA target and verified FBCNN/DE-GAN checkpoints are unavailable |
| 9 | Four-configuration integration | `IN PROGRESS` | Reusable C0 runner, strict configuration, failure stops, diagnostics, snapshots, and two smoke runs exist; learned variants remain |
| 10 | Development-only tuning | `WAITING FOR INPUT` | Requires completed development dataset and integrated pipeline |
| 11 | Final comparative evaluation | `WAITING FOR INPUT` | Requires frozen configuration and held-out final dataset |
| 12 | Ablation and error analysis | `NOT STARTED` | Requires final experiment runner and real outputs |
| 13 | Streamlit demonstration | `NOT STARTED` | Streamlit and the C0 runner are available; OCR and learned variants remain unavailable |
| 14 | Report and final packaging | `NOT STARTED` | Requires measured experimental results |

## Completed work

### Repository and environment

- [x] Created `configs/`, `data/`, `models/`, `src/`, `scripts/`, `tests/`, `outputs/`, `app/`, and `docs/` directories.
- [x] Created `.venv`.
- [x] Added `pyproject.toml` and phase-specific requirement files.
- [x] Added `.gitignore` rules for raw data, model checkpoints, outputs, caches, and the virtual environment.
- [x] Added a foundation environment diagnostic command.
- [x] Added explicit unresolved decisions in `project_decisions.yaml`.

### Core implementation

- [x] Strict YAML configuration loader.
- [x] Explicit failure for missing or unresolved configuration values.
- [x] RGB/grayscale `uint8` image validation.
- [x] Shared pipeline context and stage-result contracts.
- [x] RGB image decoding with Pillow.
- [x] Lossless PNG intermediate-image saving.
- [x] Streaming SHA-256 file hashing utility.
- [x] Monotonic runtime measurement utility.

### Evaluation implementation

- [x] Explicit Unicode and whitespace normalization policy.
- [x] Dependency-free Levenshtein distance.
- [x] Character Error Rate.
- [x] Word Error Rate.
- [x] Explicit undefined result for an empty reference.
- [x] Recovery fraction.
- [x] Explicit undefined result when the ceiling-to-baseline gap is zero.
- [x] Preservation of negative and greater-than-one recovery values.

### Dataset preparation

- [x] Created empty raw, transcript, manifest, processed, development, and fixture directories.
- [x] Created the short dataset collection guide.
- [x] Mark document/file-mode and natural-photo controls as required in the short guide.
- [x] Added one deterministic synthetic document pair for smoke testing only.
- [ ] Select the primary messaging platform.
- [ ] Collect the five-pair platform pilot.
- [ ] Create verified pilot transcripts.

## Test status

Last verified command:

```bash
.venv/bin/python -m pytest -q
```

Last verified result:

```text
91 passed in 2.10s
```

Last measured source coverage: **86%**.

Foundation environment check: **passed**.

Full environment audit still reports these future-phase dependencies as unavailable:

- pytesseract
- Tesseract executable
- PyTorch
- torchvision

OpenCV 4.11, Streamlit, and scikit-image are available.

## Unresolved decisions

No value in this table may be silently guessed.

| Decision | Current value | Needed before |
| --- | --- | --- |
| Primary messaging platform | `null` | Five-pair platform pilot |
| Platform version | `null` | Pilot record completion |
| Capture device | `null` | Five-pair platform pilot |
| Receiving device | `null` | Five-pair platform pilot |
| Final dataset size, 80-100 | `null` | Full collection planning |
| Development-set size | `null` | Split generation |
| Split random seed | `null` | Split generation |
| Tesseract language | `null` | OCR evaluation |
| Tesseract page-segmentation mode | `null` | Frozen OCR configuration |
| Learned inference target, CPU or CUDA | `null` | PyTorch installation |
| FBCNN checkpoint path and hash | `null` | Learned Stage 3 verification |
| DE-GAN checkpoint path and hash | `null` | Learned Stage 4 verification |

## Phase gates and detailed checklist

### Phase 0 — Requirements and feasibility lock

Status: `WAITING FOR INPUT`

- [x] Read the proposal.
- [x] Read the implementation blueprint.
- [x] Record unresolved decisions instead of inventing values.
- [ ] Choose the primary messaging platform.
- [ ] Record capture and receiving devices.
- [ ] Choose an 80-100 document target.
- [ ] Choose the CPU/CUDA deployment target.
- [ ] Verify model source, license, checkpoint availability, and hashes.

Gate: All external dependencies and human decisions needed for collection and model verification are recorded.

### Phase 1 — Repository and foundation

Status: `COMPLETE`

- [x] Create repository structure.
- [x] Create virtual environment.
- [x] Add packaging and dependency groups.
- [x] Implement configuration loading.
- [x] Implement shared image and stage contracts.
- [x] Implement image I/O.
- [x] Add foundation tests.
- [x] Run environment check and test suite.

Gate evidence: foundation environment check passes and all 22 current tests pass.

### Phase 2 — Evaluation engine

Status: `IN PROGRESS`

- [x] Text normalization.
- [x] Edit distance.
- [x] CER.
- [x] WER.
- [x] Recovery fraction.
- [x] Metric edge-case tests.
- [x] Evaluation result schema.
- [x] Tesseract OCR wrapper with explicit configuration.
- [ ] OCR dependency and executable verification.
- [x] OCR wrapper tests with a controlled command runner.
- [ ] One real OCR smoke test.

Gate: Every metric and OCR operation passes tests, including undefined edge cases and one real Tesseract invocation.

### Phase 3 — Dataset acquisition and validation

Status: `IN PROGRESS`

- [x] Dataset collection guide.
- [x] Empty protected data directories.
- [x] Header-only manifest template.
- [x] Manifest parser and schema validation.
- [x] Transcript validation.
- [x] SHA-256 extraction in metadata records.
- [x] JPEG metadata extraction.
- [ ] Pair validation.
- [ ] Registration and overlap-mask generation.
- [ ] Document-level split generation.
- [ ] Five genuine pilot pairs.
- [ ] Verified pilot transcripts.

Gate: Every accepted record has a real original, transmitted image, transcript, category, pair ID, and explicit metadata status.

### Phase 4 — Classical geometry

Status: `IN PROGRESS`

- [x] Page-edge detection with explicit configuration.
- [x] Quadrilateral selection and validation.
- [x] Normalized DLT homography from scratch.
- [x] Inverse bilinear warping from scratch.
- [x] Hough-based skew fallback.
- [x] Record the exact source-to-canonical transform for rectification and skew fallback.
- [x] Synthetic identity, translation, interpolation, projective, and degeneracy tests.
- [x] OpenCV homography and warp comparison tests.
- [ ] Inspect geometry outputs on genuine pilot pairs.

Gate: Synthetic transforms pass and real pilot geometry outputs can be inspected.

### Phase 5 — Classical illumination

Status: `COMPLETE`

- [x] Automatic or explicitly configured polarity detection.
- [x] Fixed or bounded text/stroke-scale background-kernel selection.
- [x] Morphological-closing or median background-field estimation.
- [x] Safe illumination normalization with finite-value and clipping checks.
- [x] Optional configuration-controlled CLAHE.
- [x] Observable illumination-field and parameter diagnostics.
- [x] Explicit unchanged-input fallback on unsafe correction.
- [x] Uniform-field, synthetic-gradient, RGB/grayscale, polarity, and invalid-parameter tests.

Gate evidence: The synthetic gradient background standard deviation is reduced by at least 65%, dark strokes remain below the asserted intensity bound, uniform input is unchanged, and all safety/contract tests pass.

### Phase 6 — Classical JPEG repair

Status: `COMPLETE`

- [x] Resolve the luminance quantization table through JPEG component metadata.
- [x] Extract a raw compression-severity statistic from explicitly configured natural-order DCT positions.
- [x] Original JPEG block-mask generation.
- [x] Block-mask transformation to canonical coordinates.
- [x] Configured Sobel edge-strength and protection maps.
- [x] Edge-preserving bilateral filtered candidate.
- [x] Bounded block-local adaptive blending.
- [x] Explicit linear-clipped severity mapping and fixed-strength baseline.
- [x] Explicit metadata-free evidence fallback without fabricated tables or severity.
- [x] Explicit metadata-free conservative filtering strength and fallback status.
- [x] Identity and projective block-alignment tests.
- [x] Dimension, alpha-bound, no-op, block-locality, and edge-protection tests.

Gate evidence: Pillow table ordering and component mapping are handled explicitly; a lower-quality real JPEG produces a larger raw statistic; identity and projective masks remain aligned; configured repair preserves dimensions, bounds alpha, remains local to the block mask, and reduces blending at strong edges.

### Phase 7 — Classical binarization

Status: `COMPLETE`

- [x] Deterministic Otsu from scratch with uniform-image and tie handling.
- [x] Sauvola with integral images and explicit padding from scratch.
- [x] Conservative connected-component cleanup with local-context preservation.
- [x] OpenCV Otsu and scikit-image Sauvola comparison tests.
- [x] Binary value, dimension, RGB/grayscale, punctuation, and invalid-configuration tests.
- [x] Temporary geometry-to-binarization smoke test on the local WhatsApp control pair.
- [x] Complete reusable C0 runs on the tracked synthetic fixture and local WhatsApp control.

Gate evidence: The custom methods match their reference implementations; cleanup removes an isolated speck while preserving nearby punctuation; the reusable runner produces contract-valid binary outputs, diagnostics, configuration snapshots, and run reports for both integration inputs.

### Phase 8 — Learned model integration

Status: `WAITING FOR INPUT`

- [ ] Choose CPU or CUDA PyTorch installation.
- [ ] Acquire FBCNN source and checkpoint.
- [ ] Record FBCNN commit, license, filename, and SHA-256.
- [ ] Verify original FBCNN inference.
- [ ] Implement and test FBCNN adapter.
- [ ] Acquire DE-GAN source and checkpoint.
- [ ] Record DE-GAN commit, license, filename, and SHA-256.
- [ ] Verify original DE-GAN inference.
- [ ] Implement and test DE-GAN adapter.
- [ ] Implement tiling only if verified as necessary.

Gate: Both adapters reproduce verified reference inference behavior.

### Phase 9 — Configuration runner

Status: `IN PROGRESS`

- [x] Implement C0.
- [ ] Implement C3.
- [ ] Implement C4.
- [ ] Implement C34.
- [ ] Cache identical shared-stage outputs.
- [x] Record explicit C0 stage failures and fallbacks.
- [x] Save C0 configuration snapshots, intermediate images, diagnostics, and run metadata.

Gate: All configurations use the intended methods and share bit-identical cached stages where required.

### Phases 10-12 — Experiments and analysis

Status: `WAITING FOR INPUT`

- [ ] Tune only on the development set.
- [ ] Freeze configuration and hashes.
- [ ] Run final held-out evaluation.
- [ ] Calculate category metrics and paired confidence intervals.
- [ ] Run classical-stage ablations.
- [ ] Produce failure-case traces.
- [ ] Generate tables and figures from real run records.

Gate: Every reported value is traceable to an input, configuration, and saved run record.

### Phase 13 — Demonstration application

Status: `NOT STARTED`

- [ ] Upload validation.
- [ ] C0/C3/C4/C34 selection.
- [ ] Stage-by-stage image display.
- [ ] OCR comparison.
- [ ] Runtime and warning display.
- [ ] Output downloads.
- [ ] Optional ground-truth scoring.

Gate: The application calls the same runner as experiments and reproduces its outputs.

### Phase 14 — Report and packaging

Status: `NOT STARTED`

- [ ] Generate tables and figures from measured results.
- [ ] Complete methodology and limitations.
- [ ] Complete failure analysis.
- [ ] Add checkpoint and dependency provenance.
- [ ] Run clean-environment reproduction.
- [ ] Complete final repository audit.

Gate: Another user can set up the project, provide permitted data and checkpoints, reproduce the experiments, and launch the application.

## Next implementation increment

The next implementation increment returns to the evaluation engine for the first OCR comparison:

1. Install and verify the Tesseract executable and `pytesseract` wrapper.
2. Create a manually checked transcript for only the text visible in the WhatsApp control image.
3. Run one fixed OCR configuration on the original screenshot, transmitted JPEG, artifact output, and binary output.
4. Save predicted text, CER, WER, runtime, and undefined-metric reasons.
5. Keep this result labeled as a digital-control smoke test, not final research evidence.

Final repair thresholds and blends will remain unresolved until genuine pilot JPEG metadata and development images exist. The real OCR smoke test will remain unchecked until the Tesseract executable is installed. The five-pair pilot will remain unchecked until genuine data is supplied.

## Change log

| Date | Change | Verification |
| --- | --- | --- |
| 11 October 2026 | Created implementation tracker from the current repository state | Cross-checked current files, configuration, environment audit, and last test run |
| 11 October 2026 | Added evaluation result schema, explicit Tesseract wrapper, header-only manifest, manifest validation, and transcript validation | 33 tests passed; source coverage 82%; header-only manifest command passed |
| 11 October 2026 | Added observed image/JPEG metadata extraction, serialization, SHA-256 calculation, and metadata CLI | 36 tests passed; source coverage 85%; empty manifest produced zero records without fabrication |
| 11 October 2026 | Added normalized DLT, point projection, and inverse bilinear warping; fixed floating-point border handling found by tests | 42 tests passed; source coverage 85%; six focused homography tests passed |
| 11 October 2026 | Installed OpenCV 4.11; added configurable page detection, corner ordering, page rectification, Hough skew fallback, explicit failure reporting, and OpenCV comparisons | 49 tests passed; source coverage 85%; real pilot inspection remains pending |
| 11 October 2026 | Added polarity-aware illumination correction with fixed or text-scale kernel selection, safe normalization, optional CLAHE, diagnostic images, and an explicit safety fallback | 56 tests passed; source coverage 85%; synthetic-gradient and uniform-field gates passed |
| 11 October 2026 | Added one deterministic synthetic original/degraded document pair, transcript, usage warning, and reproducible generator | Visual inspection passed; 56 tests passed; fixture is explicitly excluded from real results |
| 11 October 2026 | Added component-aware JPEG quantization evidence, raw severity extraction, source-grid block masks, geometry-aware mask propagation, explicit evidence fallback, and transform recording for skew fallback | 67 tests passed; source coverage 85%; identity/projective alignment and strong/weak JPEG tests passed |
| 11 October 2026 | Added configured Sobel edge protection, bilateral candidate filtering, linear or fixed severity mapping, bounded block-local blending, metadata-free conservative fallback, and diagnostic images | 74 tests passed; source coverage 85%; dimensions, alpha bounds, locality, no-op, and edge-protection tests passed |
| 11 October 2026 | Added custom deterministic Otsu, integral-image Sauvola, conservative context-aware component cleanup, reference comparisons, and Stage 4 diagnostics | 83 tests passed; source coverage 86%; temporary WhatsApp control completed geometry through binarization with a contract-valid 370x898 binary output |
| 11 October 2026 | Added reusable C0 orchestration, strict smoke-test configuration loading, metadata-dimension validation, stop-on-failure behavior, lossless intermediates, diagnostic images, snapshots, reports, CLI, and overwrite protection | 91 tests passed; source coverage 86%; tracked synthetic fixture and local WhatsApp control both completed C0 |

# Implementation Tracker

Project: Classical vs. Learned: A Stage-wise Comparison of Document Image Restoration for Compression-Degraded Photographs

Last updated: 12 October 2026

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
| 0 | Requirements and feasibility lock | `WAITING FOR INPUT` | Proposal and blueprint reviewed; CPU hardware target and checkpoints are resolved, while platform/device details, dataset size, and frozen OCR settings remain unresolved |
| 1 | Repository and foundation | `COMPLETE` | Folder structure, packaging, `.venv`, configuration loader, image contracts, image I/O, utilities, environment check, and tests exist |
| 2 | Evaluation engine | `COMPLETE` | Metrics, fixed OCR comparison, per-document scoring, aggregation, paired bootstrap, and explicit failure records are tested; Tesseract 5.3.4 completed a real synthetic-fixture smoke test |
| 3 | Dataset acquisition and validation | `IN PROGRESS` | Pair validation, channel comparison, feature-verified registration, and grouped split generation exist; two verified WhatsApp pilot pairs are present, while thresholds, split decisions, and three more pilot pairs remain |
| 4 | Classical geometry correction | `IN PROGRESS` | Detection, custom rectification, skew fallback, and OpenCV comparisons pass synthetic tests; real pilot inspection remains |
| 5 | Classical illumination correction | `COMPLETE` | Polarity, bounded text-scale/fixed background estimation, safe normalization, optional CLAHE, diagnostics, and fallback behavior pass tests |
| 6 | Classical JPEG artifact repair | `COMPLETE` | Component-aware severity, transformed block masks, edge-preserving candidate filtering, bounded blending, edge protection, fixed baseline, and metadata-free fallback pass tests |
| 7 | Classical binarization | `COMPLETE` | Custom Otsu/Sauvola, conservative cleanup, reference comparisons, and reusable C0 fixture runs pass |
| 8 | Pretrained model integration | `COMPLETE` | Hash-verified FBCNN and DE-GAN CPU adapters preserve the shared image contracts and reproduce the published architecture, preprocessing, padding, and threshold behavior |
| 9 | Four-configuration integration | `COMPLETE` | C0/C3/C4/C34 completed both real pilot pairs with zero failures; the runner loaded only required adapters and recorded 16 shared-stage cache hits |
| 10 | Development-only tuning | `WAITING FOR INPUT` | Requires completed development dataset and integrated pipeline |
| 11 | Final comparative evaluation | `WAITING FOR INPUT` | Requires frozen configuration and held-out final dataset |
| 12 | Ablation and error analysis | `IN PROGRESS` | A1-A4 infrastructure, stage contrasts, interaction, comparison table, and masked PSNR/SSIM exist; real C0/C3/C4/C34 smoke outputs exist, while real ablations and frozen-data analysis remain |
| 13 | Streamlit demonstration | `IN PROGRESS` | App now lazily loads verified learned adapters and supports stage display, OCR, runtimes, warnings, and downloads; a redistributable example gallery remains optional work |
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
- [x] Added two genuine WhatsApp original/transmitted pilot pairs with verified transcripts.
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
181 passed
```

Last measured source coverage: **90%**.

Foundation environment check: **passed**.

Full environment audit: all declared components are available. DE-GAN's
published TensorFlow 1.13.1 environment is incompatible with Python 3.12, so
the exact generator topology and HDF5 weights run under TensorFlow CPU 2.20.0.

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
| Learned inference target, CPU or CUDA | `cpu` (decided 12 October 2026) | PyTorch installation |
| Pair-validation aspect-ratio tolerance | `null` | Pilot pair validation |
| Registration detector, model, and thresholds (`configs/registration.yaml`) | `null` | Pair registration |
| Per-category development counts | `null` | Split generation |
| FBCNN checkpoint path and hash | recorded in `configs/models.yaml` and `project_decisions.yaml` | Learned Stage 3 verification complete |
| DE-GAN checkpoint path and hash | recorded in `configs/models.yaml` and `project_decisions.yaml` | Learned Stage 4 verification complete |

## Phase gates and detailed checklist

### Phase 0 — Requirements and feasibility lock

Status: `WAITING FOR INPUT`

- [x] Read the proposal.
- [x] Read the implementation blueprint.
- [x] Record unresolved decisions instead of inventing values.
- [ ] Choose the primary messaging platform.
- [ ] Record capture and receiving devices.
- [ ] Choose an 80-100 document target.
- [x] Choose the CPU/CUDA deployment target (CPU).
- [x] Verify model source, license, checkpoint availability, and hashes.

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

Status: `COMPLETE`

- [x] Text normalization.
- [x] Edit distance.
- [x] CER.
- [x] WER.
- [x] Recovery fraction.
- [x] Metric edge-case tests.
- [x] Evaluation result schema.
- [x] Tesseract OCR wrapper with explicit configuration.
- [x] OCR dependency and executable verification.
- [x] OCR wrapper tests with a controlled command runner.
- [x] Strict OCR configuration loader that fails while values are unresolved.
- [x] Per-document text and image scoring with one normalization policy.
- [x] Reference comparison: recovery, absolute CER change, and relative CER reduction with undefined reasons.
- [x] Undefined recovery for a nonpositive reference gap.
- [x] Macro/micro/median/IQR aggregation, change classification, recovery exclusion counts, and seeded paired bootstrap by document or source group.
- [x] Original-reference and transmission-baseline OCR command (`scripts/06_ocr_baselines.py`).
- [x] One real OCR smoke test.

Gate evidence: Tesseract 5.3.4 with English language data ran successfully on the synthetic fixture; all four image roles produced predicted text, CER, WER, runtime, and recovery records under one fixed smoke-test configuration. Failures are represented explicitly and are not scored as empty OCR.

### Phase 3 — Dataset acquisition and validation

Status: `IN PROGRESS`

- [x] Dataset collection guide.
- [x] Empty protected data directories.
- [x] Header-only manifest template.
- [x] Manifest parser and schema validation.
- [x] Transcript validation.
- [x] SHA-256 extraction in metadata records.
- [x] JPEG metadata extraction.
- [x] Pair validation: files, decoding, extension/format, recorded hashes, byte identity, EXIF-aware aspect ratio, transcript.
- [x] Observed channel comparison: size, resolution, quantization, chroma sampling, EXIF, and ICC changes.
- [x] Registration and overlap-mask generation with explicit thresholds (`scripts/04_register_pairs.py`).
- [x] Document-level grouped stratified split generation and leakage check (`scripts/05_build_splits.py`).
- [x] Diagnose the first pilot's native-original OCR failure without changing frozen research settings.
- [ ] Registration thresholds selected on genuine pilot pairs.
- [ ] Five genuine pilot pairs (2 of 5 currently available).
- [ ] Verified pilot transcripts (2 of 5 currently available).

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

Status: `COMPLETE`

- [x] Choose CPU or CUDA PyTorch installation: CPU; PyTorch 2.10.0+cpu and torchvision 0.25.0+cpu are installed in the current Linux x86_64 `.venv`.
- [x] Acquire FBCNN source and checkpoint.
- [x] Record FBCNN commit, license, filename, and SHA-256.
- [x] Verify original FBCNN checkpoint loading and CPU inference path.
- [x] Implement and test FBCNN adapter with strict loading, RGB/dimension preservation, bounded-memory tiling, blending, and recorded diagnostics.
- [x] Acquire DE-GAN source and checkpoint.
- [x] Record DE-GAN commit, license, filename, and SHA-256.
- [x] Verify DE-GAN's published architecture, HDF5 topology, grayscale conversion, white padding, non-overlapping 256-pixel tiling, and 0.95 threshold under TensorFlow CPU 2.20.0.
- [x] Implement and test DE-GAN adapter with same-size `{0,255}` grayscale output.
- [x] Keep FBCNN tiling explicit and smoke-only; use DE-GAN's exact published tiling behavior.

Gate evidence: both checkpoint digests are checked before loading; FBCNN strictly
matched all state-dict keys and DE-GAN's legacy HDF5 loaded topologically without
mismatch. Both adapters passed isolated CPU inference and the two-pilot combined run.

### Phase 9 — Configuration runner

Status: `COMPLETE`

- [x] Implement C0.
- [x] One runner with selectable Stage 3/Stage 4 strategies for C3, C4, and C34 (`src/pipeline/runner.py`).
- [x] Learned stages fail explicitly with a recorded reason or traceback; no method is substituted under a learned label.
- [x] Connect verified FBCNN and DE-GAN adapters through an explicit `--models-config` option and lazy per-variant loading.
- [x] Cache identical shared-stage outputs under keys chained from input hash, stage configuration, adapter identity, and upstream keys.
- [x] Record explicit C0 stage failures and fallbacks.
- [x] Save C0 configuration snapshots, intermediate images, diagnostics, and run metadata.

Gate: All configurations use the intended methods and share bit-identical cached stages where required.

Gate evidence: C0/C3/C4/C34 completed both real pilot records with zero document
or variant failures, and the shared cache recorded 16 hits and 16 misses.

### Phases 10-12 — Experiments and analysis

Status: `IN PROGRESS`

- [ ] Tune only on the development set.
- [ ] Freeze configuration and hashes.
- [ ] Run final held-out evaluation.
- [ ] Calculate category metrics and paired confidence intervals.
- [x] Experiment runner over manifest records with split filtering, per-document failure isolation, run records, and OCR scoring (`scripts/07_run_experiment.py`).
- [x] Classical-stage ablations A1-A4 with pass-through removal and coordinate-correct block masks.
- [x] Stage-wise contrasts with grouped paired bootstrap intervals, learned-stage interaction term, and explicit-unavailable comparison table.
- [x] Masked PSNR/SSIM, unavailable without verified alignment.
- [ ] Run classical-stage ablations on real data.
- [x] Produce per-document C0/C3/C4/C34 traces from the two real pilot runs.
- [ ] Generate tables and figures from real run records.

Gate: Every reported value is traceable to an input, configuration, and saved run record.

### Phase 13 — Demonstration application

Status: `IN PROGRESS`

- [x] Upload validation.
- [x] C0/C3/C4/C34 and A1-A4 selection.
- [x] Stage-by-stage image display.
- [x] OCR comparison (activates once `configs/ocr.yaml` and Tesseract are available).
- [x] Runtime and warning display.
- [x] Output downloads.
- [x] Optional ground-truth scoring.
- [x] Verify OCR comparison with the project-local Tesseract 5.3.4 installation.
- [x] Lazily load the verified learned adapter(s) required by the selected variant.
- [ ] Preloaded example gallery of redistributable images.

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

The next increment needs genuine input rather than another assumed parameter:

1. Collect three more verified original/WhatsApp/transcript pairs to complete the five-pair pilot.
2. Record the platform version, capture device, receiving device, retrieval method, target dataset size, and split seed.
3. Inspect geometry outputs on all five pilot pages and select OCR/pipeline settings using development data only.
4. Freeze those settings and hashes before any held-out final evaluation.

The present learned and classical run is integration-smoke evidence only. Its
two-document CER/WER values and 512/32 FBCNN tiling must not be reported as final
research results.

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
| 12 October 2026 | Added pair validation, observed channel comparison, feature-verified pair registration with overlap masks, grouped stratified splits with leakage checks, strict OCR configuration loading, per-document scoring and reference comparison, aggregation and paired bootstrap statistics, scripts 04-06, and undefined recovery for a nonpositive reference gap | 131 tests passed; source coverage 88%; all new scripts smoke-tested on a temporary fixture manifest; registration and OCR commands fail clearly while their configurations are unresolved |
| 12 October 2026 | Applied EXIF orientation when loading images; recorded orientation in image metadata; made the C0 metadata-dimension check, JPEG block-grid mask, channel comparison, and pair validation orientation-aware; corrected the stale artifact-repair module description | 143 tests passed; source coverage 88%; all eight orientations match Pillow, rotated block grids land on the expected upright rows/columns, and an EXIF-rotated fixture completes C0 with quantization-aware repair |
| 12 October 2026 | Generalized the C0 runner into one variant runner for C0/C3/C4/C34 and ablations A1-A4 with content-keyed shared-stage caching and explicit learned-stage failure; added masked PSNR/SSIM, stage contrasts, interaction term, comparison table, manifest experiment runner (`scripts/07_run_experiment.py`), and the Streamlit demo with testable support code | 167 tests passed; source coverage 90%; shared stages verified identical across variants; synthetic upright, perspective, and shadow documents complete C0 while a blank page fails explicitly; app boots headless and renders under Streamlit AppTest |
| 12 October 2026 | Recorded CPU as the learned inference target and installed PyTorch 2.10.0 and torchvision 0.25.0 | Import check passed; FBCNN and DE-GAN sources and checkpoints are not yet acquired |
| 12 October 2026 | Acquired official FBCNN and DE-GAN sources and checkpoints with commit/license/hash provenance; installed CPU-only PyTorch 2.10.0 and torchvision 0.25.0; strictly loaded FBCNN and ran a shape-preserving fixture inference | FBCNN 71,921,796-parameter state dict matched completely and a 512x512 CPU inference was finite; DE-GAN HDF5 is downloaded but remains unverified because its official TensorFlow 1.13.1 runtime is incompatible with Python 3.12 |
| 12 October 2026 | Installed TensorFlow CPU 2.20.0 with NumPy held at 1.26; implemented hash-verified FBCNN and DE-GAN adapters, explicit learned configuration loading, CLI/app integration, and relative OCR runtime-path handling | 181 tests passed; DE-GAN strict HDF5 load and binary contract passed; C0/C3/C4/C34 completed two real pilots with zero failures and 16 cache hits |
| 11 October 2026 | Installed the OCR Python dependency and a project-local Tesseract 5.3.4 runtime; added strict OCR configuration loading, fixed multi-image comparison, explicit failure records, CER/WER/recovery output, text/config snapshots, and a CLI | 98 tests passed; source coverage 86%; real Tesseract run succeeded on original, transmitted, C0 artifact, and C0 binary synthetic-fixture images |
| 11 October 2026 | Registered the first genuine WhatsApp pilot pair, verified its page-1 transcript against the trusted PDF, extracted channel metadata, and ran C0 plus OCR; made recovery undefined for a nonpositive original-to-baseline gap | 99 tests passed; C0 completed; raw original CER 0.9871, transmitted CER 0.3650, artifact-output CER 0.1139, binary-output CER 0.2615; recovery correctly marked undefined |
| 11 October 2026 | Diagnosed the native-original OCR inversion with controlled scale, smoothing, alignment, and PSM tests | Pair alignment response 0.963 with near-zero shift; quarter resize reduced CER to 0.5262; mild smoothing reduced it to 0.3877; PSM changes did not cure native failure; periodic/moiré texture identified as the primary cause |
| 11 October 2026 | Registered and evaluated PILOT_0002 using a preserved user transcription and a visually verified evaluation transcript; separated raw endpoint, stage-wise, and common-geometry comparisons | Same-size pair alignment response 0.9915; raw CER 0.5187→0.8120; common-geometry CER 0.0673→0.0840; geometry produced the end-to-end gain while later unfrozen stages slightly worsened the geometry-only baseline |
| 25 October 2026 | Added an opt-in schema-V2 classical path with conservative right-angle orientation scoring, bright/folded-page masking and rectification, page-masked polarity/illumination, no-reference stage quality gates, adaptive Sauvola sizing, full diagnostics, demo discovery, and explicit V1 compatibility | 188 tests passed, including V2 C0/C3/C4/C34 integration; V1 fixture stage PNGs and configuration remained byte-identical; development-only smoke OCR improved Pilot 1 artifact CER 0.1139→0.0524 and binary CER 0.2615→0.1178, improved Pilot 2 artifact CER 0.0933→0.0853 and binary CER 0.0920→0.0907, and did not change the fixture artifact CER; V2 remains unfrozen and these values are not final research results |
| 2 December 2026 | Ran the SmartDoc-QA study (4,260 captures x capture-only / simulated WhatsApp / resize-only control, baseline + C0, C3, C4, C34, A1-A4) at native resolution on the Slurm cluster, then an exploratory study of scale-normalised geometry (optional `working_long_edge` and `identity_fallback`, both off by default), no-illumination, and Sauvola 25/0.15 variants, with a pre-registered even/odd document dev/test split; merged the V2/V3 branch (without its dataset deletions) | 234 tests passed; frozen results in `docs/smartdoc_qa_complete_experimental_results.md`; exploratory results in `docs/smartdoc_qa_improved_variants/`: best variant D lowers CER vs the frozen C0 by 0.214 [0.167, 0.262] (native) and 0.158 [0.132, 0.185] (simulated) on all 4,260 images, also under PSM 3 on 1,500; exploratory, not frozen, not evaluated on the real WhatsApp pages |

# SmartDoc-QA integration

This document records how the existing C0 pipeline was run on SmartDoc-QA
(Nayef et al., CBDAR 2015; Zenodo record 5293201, CC-BY-4.0), what in the
repository did not fit, what was added, and what was deliberately **not**
changed. Results are written to the run directory, not to Git.

## 1. What SmartDoc-QA is (and is not)

Verified on the extracted archive (zip MD5 `643c5e54…` matches Zenodo; all 29,883
files match the bundled `md5checklist.chk`).

* 30 paper documents: D1-10 contemporary documents (English), D11-20 old
  administrative letters from the Tobacco collection (English), D21-30 shop and
  toll receipts (French; language inferred from the transcriptions, not stated in
  the README).
* 4,260 photographs: 2 phones (Samsung Galaxy S4 4128x3096, Nokia Lumia 920
  3264x2448) x 2,130 captures each. All are RGB JPEG with EXIF orientation 1.
* Capture factors are encoded in the file name `S|M_Img_<OS>_D<doc>_L<light>_r35_a<a>_b<b>[_Mb<n>|_Ob<n>]`:
  `S` single / `M` multiple distortions; light L1-L5; viewing angles a, b;
  motion blur `Mb`, out-of-focus blur `Ob`.
  Observed combinations: `S` = light L1-L5 on the parallel position (300 images),
  or motion/out-of-focus blur under L2 on the parallel position (360); `M` =
  light L2-L4 x 5 positions x {no blur, motion, out-of-focus} (3,600).
* Ground truth: `Ground_truth/page_<N>.txt`, manually keyed text of document N
  (the README says `<N>.txt`; the real names are `page_<N>.txt`). Some files carry
  a UTF-8 BOM, all but one use CRLF, and they contain typographic quotes.
* `Original_documents/page_<N>.{pdf,tif,jpg}`: the digital originals. They are
  **not** photographs and are not pixel-aligned with any capture.
* `Results_{Tesseract,Finereader}` and `OCR_Accuracy_*`: the dataset authors' own
  OCR output and ISRI accuracy reports (older engines; not used here).

**It is not a transmission-channel dataset.** There is no original/transmitted
pair, no messaging platform, no re-compression. The degradations are capture
distortions (illumination, perspective, blur). The JPEG-artifact stage of the
pipeline is therefore not the primary target of this dataset.

## 2. Incompatibilities with the existing repository

| # | Existing component | Assumption | SmartDoc-QA | Handling |
|---|---|---|---|---|
| 1 | `dataset/manifest.py` (`REQUIRED_COLUMNS`, `ALLOWED_CATEGORIES`) | 20 columns incl. `original_path`, `transmitted_path`, platform fields, hashes; 6 fixed categories | no original/transmitted pair; 3 different categories | new manifest schema (`MANIFEST_COLUMNS` in `smartdoc_qa.py`); existing validator untouched |
| 2 | `experiments.run_experiment` | needs `original_path` (ceiling) and `transmitted_path`; reports recovery fraction | no untransmitted photo of the same scene | new `smartdoc_experiment.process_capture`; baseline = unrestored capture; **no ceiling, no recovery fraction** |
| 3 | `scripts/01-06` (pair validation, registration, channel comparison, splits) | original/transmitted pairs | none | not used; nothing fabricated |
| 4 | Frozen C0 parameters (`configs/c0.yaml`) | tuned/adopted for 1286-1600 px WhatsApp images | 12 MP captures | working-resolution cap, see 3.2 |
| 5 | Artifact repair evidence | the input pixels are the decoded JPEG, block grid intact | any resampling breaks the grid | metadata withheld after resizing -> declared metadata-free fallback |
| 6 | Page orientation | upright pages | every capture shows a portrait page turned a quarter turn | dataset-level orientation, see 3.1 |
| 7 | `load_ocr_settings` / frozen OCR | `eng`, PSM 11 | receipts are French | unchanged for the primary result; limitation |
| 8 | `transcript_validator.validate_transcript` | NFC, LF, valid UTF-8 | BOM + CRLF present | the validator reads in text mode, so it neither sees the BOM nor `\r`; reports all 30 as valid. Existing behaviour, left as is; the adapter decodes with `utf-8-sig` |
| 9 | Environment | - | session cgroup memory limit is 2 GiB | see 3.2 |

## 3. Protocol decisions (and why)

### 3.1 Capture orientation
All captures have the page rotated by a quarter turn (phone held landscape). The
pipeline's skew fallback is limited to +-15 degrees and Tesseract was run without
orientation detection, so unrotated captures are unreadable. The adapter treats
every capture as if its EXIF orientation were **6** (rotate 90 degrees clockwise)
and updates the metadata given to the pipeline to match, which is how the
pipeline already treats a real EXIF tag. The same rotated array is OCR'd for the
baseline and fed to C0, so the comparison is like for like. The direction was
checked empirically on 8 captures with the four candidate rotations (none, 90 CW,
90 CCW, 180): on the 3 sharp captures CER was 0.23-0.30 with 90 CW and
0.80-0.93 otherwise. (Blurred captures are unreadable in any orientation.)
`--rotation none` disables this.

### 3.2 Working resolution
One 12 MP capture needs about 1.7 GB in the illumination stage alone and more in
Sauvola's smooth rendering, so native resolution cannot run under a 2 GiB limit.
Captures are therefore reduced (area interpolation, never upscaled) so the long
edge is at most **2048 px**, identically for baseline and restored paths
(`--max-long-edge`; 0 = native). 2048 px keeps the scale in the regime the frozen
parameters were chosen for (<= 1600 px). Consequences:

* absolute CER/WER values are specific to this working resolution and are not
  comparable with the dataset authors' native-resolution OCR numbers;
* the artifact-repair stage runs in its metadata-free fallback (strength 0.1,
  uniform) because quantization tables and the 8x8 grid no longer describe the
  resampled pixels.

### 3.3 OCR and metrics
Existing code, unchanged: Tesseract 5.5.3 (conda-forge), `--oem 1`, language `eng`,
PSM 11 from `configs/ocr.yaml` (**primary**), NFC + whitespace collapse + case and
punctuation preserved. CER/WER are the repository's definitions (unit-cost
Levenshtein / reference length). `rapidfuzz` is used as an exact accelerator for
the distance (pure Python needed ~6 s per 4k-character page); equality with the
repository implementation is asserted in tests. PSM 3 (`configs/smartdoc_ocr_psm3.yaml`,
declared before seeing results) is reported as a sensitivity analysis on the
30-image subset only.

Aggregates: mean and median per group, paired difference (C0 minus baseline,
negative is better) with a 95% bootstrap CI that resamples whole **documents**
(images of one document are not independent). Pipeline failures are counted per
group and excluded from paired differences; nothing is substituted for them.

### 3.4 Parameters
No parameter was tuned on SmartDoc-QA. C0 and OCR settings are the frozen ones.

## 4. What was added / changed

New files only; no existing file was edited except `pyproject.toml`.

| File | Purpose |
|---|---|
| `src/dataset/smartdoc_qa.py` | file-name parser, category/language/distortion labelling, transcript decoding, scan + manifest I/O |
| `src/evaluation/smartdoc_experiment.py` | `prepare_capture`, per-image scoring/processing, stratified subset selection |
| `scripts/09_build_smartdoc_manifest.py` | builds `data/manifests/smartdoc_qa.csv` (4,260 rows) |
| `scripts/10_run_smartdoc_experiment.py` | parallel, resumable runner with per-image JSON records and a run log |
| `scripts/11_summarize_smartdoc.py` | tables by category / distortion / light / geometry / phone / document |
| `configs/smartdoc_ocr_psm3.yaml` | PSM 3 sensitivity configuration |
| `tests/test_smartdoc_qa.py` | 20 tests (parser, mapping, BOM, manifest, orientation, resizing, subset, edit-distance equivalence) |
| `pyproject.toml` | optional extra `smartdoc = ["rapidfuzz>=3"]` |

Not changed: all stages, the runner, C0/C3/C4/C34/A1-A4 definitions, OCR,
metrics, existing configs, the WhatsApp manifests and scripts.

## 5. Running it

```bash
conda create -p ~/envs/dip311 -c conda-forge --override-channels python=3.11 tesseract
pip install -e ".[classical,ocr,app,dev,smartdoc]"
python scripts/09_build_smartdoc_manifest.py --dataset-root <extracted dataset>
python scripts/10_run_smartdoc_experiment.py --dataset-root <extracted dataset> \
    --subset-total 30 --workers 1 --max-long-edge 2048 --save-stages all \
    --ocr-config psm11=configs/ocr.yaml --ocr-config psm3=configs/smartdoc_ocr_psm3.yaml \
    --output-dir <run dir>
python scripts/11_summarize_smartdoc.py --run-dir <run dir> --ocr psm11 psm3
```
Use `--workers 1` under a 2 GiB limit; with more memory raise `--workers` and
`--max-long-edge` (0 for native). The run is resumable: finished records are
skipped unless `--overwrite` is given.

## 6. Results actually obtained

Executed: a 30-image stratified subset (PSM 11 and PSM 3) and the first **1,000
images, in seeded random order, of a full-manifest run** (PSM 11, 2048 px cap,
C0 only). The run was stopped at 1,000 of 4,260 images by decision; it is
resumable, and records for the remaining images do not exist. Tables are in
`outputs/smartdoc_qa/{subset30,final_n1000}/summary/` (gitignored).

n = 1000, no image-level errors; C0 pipeline failures 167 (all but one are
receipts: no page quadrilateral and no skew angle, so the geometry stage fails).
Paired CER change on the 833 successful images, C0 minus baseline (negative is
better), 95% document-level bootstrap CI: overall -0.086 [-0.119, -0.045]
(0.625 -> 0.539). By category: modern -0.113 [-0.151, -0.078]; old letters -0.035
[-0.093, +0.053]; receipts -0.133 [-0.151, -0.118] on the 179 receipts that did
not fail. WER overall -0.003 [-0.086, +0.109] (no improvement). Out-of-focus
multi-distortion captures: -0.018 [-0.064, +0.029]. Lighting L4 (object casting
a shadow): +0.026 [-0.039, +0.105].

Not established: results at native resolution, results for C3/C4/C34 and the
ablations on this dataset (never run), results for the remaining 3,260 images.

## 7. Superseded for definitive results

The 2048 px runs in this document are **preliminary, resource-constrained** experiments (2 GiB login-node limit). The definitive native-resolution evaluation, including the simulated-WhatsApp condition, C3/C4/C34, A1–A4 and the resolution-matched control, is in
`docs/smartdoc_qa_complete_experimental_results.md`. The preliminary records are preserved unchanged under `outputs/smartdoc_qa/preliminary_2048px/`.

## 8. Exploratory follow-up

After the frozen native-resolution study, scale-normalised geometry (`GeometryConfig.working_long_edge`, `identity_fallback`), removal of the illumination stage and Sauvola 25/0.15 were explored (`configs/execution/c0_scaled_*.yaml`, matrix group `explore`, scripts `22`-`27`). These variants were designed after seeing SmartDoc-QA results and are **exploratory**; their selection used a pre-registered even/odd document dev/test split. Results, the pre-registration note and the window sweep are in `docs/smartdoc_qa_improved_variants/`, and the project report with the new Section 7 is `report/final_report.pdf`.

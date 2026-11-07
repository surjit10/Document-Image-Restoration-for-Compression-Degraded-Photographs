**What was run.** All 4,260 SmartDoc-QA captures were processed at **native resolution** (Samsung 4128×3096, Nokia 3264×2448; no 2048 px cap; the audit in §6 finds 0 resized inputs) through the baseline and C0, C3, C4, C34, A1–A4 under (A) *capture-only* and (B) *simulated WhatsApp transmission* (the project's `whatsapp_2026` channel preset; 4,260/4,260 simulated files verified against the preset's quantization table and expected size). A third, **resolution-matched JPEG-free control** (the simulator's resize without JPEG encoding) was added as a clearly separated sensitivity condition to split the channel effect into downscaling and compression. 25,560 (condition × image) items were attempted, each scoring the baseline and its configurations: **0 item-level errors, 0 OCR errors**; pipeline failures (Stage 1 finds neither a page nor a skew angle) are counted and reported separately.

**Main measured results** (paired ΔCER vs the same condition's unrestored input; negative is better; 95% document-level bootstrap; details §7–§14):

| | capture-only (native) | simulated WhatsApp | control (resize, no JPEG) |
|---|---|---|---|
| unrestored CER (all 4,260) | 0.802 | 0.697 | 0.692 |
| C0 (all classical) | −0.111 [−0.201, −0.011] | −0.072 [−0.099, −0.046] | −0.090 [−0.116, −0.061] |
| C3 (FBCNN) | −0.106 [−0.189, −0.014] | −0.088 [−0.116, −0.062] | −0.089 [−0.116, −0.061] |
| C4 (DE-GAN) | +0.224 [+0.101, +0.358] | +0.133 [+0.102, +0.159] | +0.129 [+0.098, +0.155] |
| C34 | +0.235 [+0.110, +0.371] | +0.130 [+0.100, +0.157] | +0.129 [+0.098, +0.155] |
| pipeline failures (of 4,260) for C0/C3/C4/C34/A2/A3/A4 | 205 | 709 | 653 |

* The simulated channel *lowered* unrestored CER by 0.105 relative to capture-only, but the control shows that this is the downscale (−0.110); JPEG compression alone added **+0.005** [+0.002, +0.008].
* Classical restoration helps in every condition; FBCNN equals the classical artifact repair at native size and is slightly better (−0.016) on the simulated input; DE-GAN binarization is harmful everywhere.
* Pipeline coverage — not OCR quality on processed images — is the main practical weakness: receipts are small in the frame, so the page detector and skew fallback fail on 14% (native), 50% (simulated) and 46% (control) of them.

**Status of the experiments.**

| status | items |
|---|---|
| Completed | capture-only × {baseline, C0, C3, C4, C34, A1–A4} × 4,260; simulated WhatsApp × the same × 4,260; resolution-matched control × the same × 4,260 (sensitivity); all validations in §19 |
| Partially completed | none (every cell has a record; 205/709/653 pipeline failures are results, not missing runs) |
| Failed | no item-level or OCR failures |
| Not performed | PSM 3 beyond the 30-image stratified subset (it has a large effect at native size — §14 — and the primary PSM 11 protocol was kept); transmission through the real WhatsApp application; the `moderate`/`harsh`/`severe` simulator presets; French OCR for the receipts; reference-based PSNR/SSIM for restoration outputs (no aligned reference exists); CPU re-execution of the learned stages on the full set (GPU/CPU equivalence was verified on 1024×1024 crops of four native images) |

**Where it ran.** Slurm jobs (`research` account) on Intel Xeon E5-2640 v4 nodes (40 logical CPUs, ~125 GB RAM); classical group: 14 CPUs / 40 GB, 12 workers, **440 min**, peak 25.7 GB; learned group: 3 jobs with one **NVIDIA GTX 1080 Ti** each (11 GB), 4 workers per GPU, 435–441 min per shard, mean GPU utilisation 87–89%, peak VRAM 8.7 GB, peak host RSS 11–14 GB per job; the control took 62–67 min (GPU shards) and 93 min (classical). FBCNN (PyTorch 2.10.0+cu126) and DE-GAN (TensorFlow 2.20) used the GPU in all 12,780 learned-group records (per-record `gpu` field); OpenCV/NumPy stages and Tesseract ran on CPU (no GPU implementation exists in the project). On 1024×1024 crops FBCNN was 24× and DE-GAN 5× faster on the GPU, with FBCNN outputs differing by at most one grey level on ~0.002% of pixels and DE-GAN binary outputs identical (§19).

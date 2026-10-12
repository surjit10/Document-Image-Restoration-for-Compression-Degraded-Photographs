# Pretrained Model Provenance

Checkpoint binaries are intentionally ignored by Git. Reproduce them from the
recorded official sources and verify their SHA-256 digests before inference.

## FBCNN color

- Repository: `https://github.com/jiaxi-jiang/FBCNN`
- Source commit: `54d1831927506b3247e2d4d245abb4f4dab1a1cd`
- License: Apache-2.0
- Official release: `https://github.com/jiaxi-jiang/FBCNN/releases/tag/v1.0`
- Checkpoint: `models/checkpoints/fbcnn/fbcnn_color.pth`
- Size: 287,755,111 bytes
- SHA-256: `8b0e4ef23d59cf7ac934a342cb31a17619e4fa4a0b3374a9d78c5174312387e8`
- Runtime verified: PyTorch 2.10.0+cpu and torchvision 0.25.0+cpu.
- Verification: all state-dict keys matched the official 71,921,796-parameter
  color architecture. A 512x512 RGB fixture crop produced a finite 512x512 RGB
  result on CPU in 5.166 seconds and predicted JPEG quality factor 35.479.

The shared adapter verifies the digest again before loading, uses the official
color architecture with strict state-dict matching, preserves RGB dimensions,
and records tile and predicted-quality diagnostics. Its current 512-pixel tiles
with 32-pixel overlap are explicitly an integration-smoke setting, not a frozen
research parameter.

## DE-GAN binarization

- Repository: `https://github.com/dali92002/DE-GAN`
- Source commit: `7281836455608337c940fa0de67cceffbc5c026d`
- Repository license: GPL-3.0
- Upstream README restriction: academic research use; contact the author for
  commercial use.
- Official weight bundle: Google Drive file
  `1J_t-TzR2rxp94SzfPoeuJniSFLfY3HM-`
- Original archive: `models/checkpoints/degan/degan_official_weights.zip`
- Archive size: 289,138,005 bytes
- Archive SHA-256: `91f33d11c87d042a00de2912e3828fe291be5247ab76a5ffb09551d47a3cc70b`
- Extracted checkpoint: `models/checkpoints/degan/binarization_generator_weights.h5`
- Extracted size: 124,215,744 bytes
- Extracted SHA-256: `e3068c8ac7034f52411d47f08e9bb32e1de1b51d4d54e052951cce0d8bf66342`

The official repository pins TensorFlow 1.13.1, which is not compatible with
this project's Python 3.12 virtual environment. The adapter recreates the exact
published generator topology under TensorFlow CPU 2.20.0. Its topological HDF5
load completed without missing or mismatched weights. It preserves the official
grayscale conversion, 256x256 non-overlapping tiles, white padding (including
the upstream extra-tile rule), and 0.95 binarization threshold. A one-tile input
completed in 2.059 seconds and returned same-size grayscale `{0, 255}` output.

Both adapters then completed C0/C3/C4/C34 integration on the two real pilot
pairs with zero variant failures. Those outputs are smoke evidence only because
the model and classical settings are not frozen and two documents cannot
support a research conclusion.

# V3 text-enhancement plan and safeguards

## Goal

Improve the readability of small text after page rectification without
silently replacing a better V2 result. This stage is deterministic and
non-generative: it resamples existing pixels and applies a bounded luminance
sharpening operation; it does not synthesize characters.

## Pipeline position

1. Run the existing V2 orientation, page detection, and rectification.
2. Preserve that image as `geometry__pre_text_enhancement.png`.
3. Resize with Lanczos interpolation, subject to the configured megapixel cap.
4. Apply thresholded unsharp masking only to the LAB luminance channel.
5. Downsample the candidate to the exact V2 dimensions and run fidelity gates.
6. Promote the candidate only when every gate passes; otherwise return the
   exact V2 geometry pixels with `fallback` status and record the reasons.

## Non-degradation controls

- V1 and V2 configurations contain no text-enhancement configuration.
- The V3 stage records requested and effective scale, round-trip PSNR,
  clipping, edge ratio, contrast ratio, and foreground-fraction change.
- The page mask and source-to-canonical transform are scaled with an accepted
  candidate, keeping downstream spatial operations consistent.
- A megapixel cap bounds memory and runtime for already-large pages.
- Every rejected candidate is retained only as a diagnostic image; it never
  becomes the input to later restoration stages.

## Evaluation rule

The no-reference fidelity gate prevents large structural changes, but it does
not prove OCR correctness. CER/WER claims must use one fixed OCR configuration
and manually verified transcripts. The provisional WhatsApp transcription is
acceptable for development tuning only, not for final research reporting.

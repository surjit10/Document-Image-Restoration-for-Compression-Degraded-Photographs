"""Document Restoration Lab: a thin Streamlit interface over the experiment pipeline.

Run with:  .venv/bin/python -m streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.core.contracts import StageStatus  # noqa: E402
from src.demo import (  # noqa: E402
    UploadError,
    available_pipeline_configs,
    ocr_status,
    outputs_zip,
    png_bytes,
    read_upload,
    recognize,
    run_demo,
)
from src.evaluation.ocr import OcrError  # noqa: E402
from src.models.checkpoints import ModelLoadError  # noqa: E402
from src.models.learned_config import load_learned_stages  # noqa: E402
from src.pipeline.runner import STANDARD_VARIANTS, StageChoice  # noqa: E402


STAGE_TITLES = {
    "geometry": "1 · Geometry",
    "illumination": "2 · Illumination",
    "artifact_repair": "3 · Artifact repair",
    "binarization": "4 · Binarization",
}
VARIANT_LABELS = {
    "C0": "C0 — All classical",
    "C3": "C3 — Learned artifact repair",
    "C4": "C4 — Learned binarization",
    "C34": "C34 — Both learned",
    "A1": "A1 — Ablation: no geometry",
    "A2": "A2 — Ablation: no illumination",
    "A3": "A3 — Ablation: no artifact repair",
    "A4": "A4 — Ablation: no binarization",
}


@st.cache_resource(show_spinner="Loading verified learned checkpoint…")
def learned_adapters(artifact_repair: bool, binarization: bool):
    """Load each large model once and only when the selected variant needs it."""

    return load_learned_stages(
        PROJECT_ROOT / "configs" / "models.yaml",
        base_dir=PROJECT_ROOT,
        artifact_repair=artifact_repair,
        binarization=binarization,
    )

st.set_page_config(page_title="Document Restoration Lab", layout="wide")
st.title("Document Restoration Lab")

configs = available_pipeline_configs(PROJECT_ROOT / "configs")
if not configs:
    st.error("No complete pipeline configuration was found in configs/.")
    st.stop()

with st.sidebar:
    config_name = st.selectbox("Pipeline configuration", list(configs))
    config = configs[config_name]
    if "smoke_test" in config.purpose:
        st.warning(f"Purpose: `{config.purpose}`. These are not frozen research parameters.")
    else:
        st.caption(f"Purpose: `{config.purpose}`")
    variant_name = st.radio(
        "Restoration configuration", list(VARIANT_LABELS), format_func=VARIANT_LABELS.get
    )
    variant = STANDARD_VARIANTS[variant_name]
    needs_artifact_model = variant.artifact_repair == StageChoice.LEARNED
    needs_binarization_model = variant.binarization == StageChoice.LEARNED
    learned = None
    if needs_artifact_model or needs_binarization_model:
        try:
            learned = learned_adapters(
                needs_artifact_model, needs_binarization_model
            )
        except (ModelLoadError, ValueError) as exc:
            st.error(f"Learned model unavailable: {exc}")
        else:
            st.caption("Verified learned checkpoint(s) loaded on CPU.")
    # DIP_OCR_CONFIG lets a machine point the demo at a local OCR config; default is configs/ocr.yaml.
    ocr_config_path = Path(os.environ.get("DIP_OCR_CONFIG", PROJECT_ROOT / "configs" / "ocr.yaml"))
    if not ocr_config_path.is_absolute():
        ocr_config_path = PROJECT_ROOT / ocr_config_path
    ocr_settings, ocr_reason = ocr_status(ocr_config_path)
    if ocr_settings is not None and "smoke_test" in ocr_config_path.name:
        st.caption(f"OCR config `{ocr_config_path.name}` is smoke-test only, not frozen research settings.")
    if ocr_settings is None:
        st.caption(f"OCR unavailable: {ocr_reason}")
    ground_truth = st.text_area(
        "Verified ground-truth text (optional)",
        help="CER/WER are shown only when verified reference text is supplied.",
    )

upload = st.file_uploader("Upload a document photograph", type=["jpg", "jpeg", "png"])
if upload is None:
    st.stop()

try:
    document = read_upload(upload.name, upload.getvalue())
except UploadError as exc:
    st.error(str(exc))
    st.stop()

height, width = document.image.shape[:2]
st.caption(
    f"{document.metadata.format} · {width}×{height} · "
    f"{document.metadata.file_size_bytes / 1024:.1f} KiB"
)
if not document.has_jpeg_evidence:
    st.info(
        "No JPEG quantization metadata is available, so classical artifact repair "
        "uses its declared metadata-free fallback."
    )

with st.spinner(f"Running {variant_name}…"):
    result = run_demo(document, config, variant, learned=learned)

if result.succeeded:
    st.success(f"{variant_name} completed.")
else:
    st.error(f"{variant_name} stopped after {result.stopped_after}: {result.failure_reason}")

columns = st.columns(5)
columns[0].image(result.input_image, caption="Input", width="stretch")
for column, (stage_name, title) in zip(columns[1:], STAGE_TITLES.items()):
    stage = result.stages.get(stage_name)
    if stage is None:
        column.caption(f"{title}: not run")
        continue
    if stage.image is not None:
        column.image(stage.image, caption=title, width="stretch")
    label = f"{stage.status.value} · {stage.method.value} · {stage.runtime_ms:.0f} ms"
    if stage.status == StageStatus.SUCCESS:
        column.caption(label)
    elif stage.status == StageStatus.SKIPPED:
        column.caption(f"{label} (removed)")
    else:
        column.warning(label)
    for warning in stage.warnings:
        column.caption(f"⚠ {warning}")

total_runtime = sum(stage.runtime_ms for stage in result.stages.values())
st.caption(f"Total pipeline runtime: {total_runtime:.0f} ms")

binarization_stage = result.stages.get("binarization")
smooth_image = (
    binarization_stage.diagnostic_images.get("smooth_rendering")
    if binarization_stage is not None
    else None
)
if smooth_image is not None:
    st.subheader("Smoothed rendering")
    st.image(smooth_image, width="stretch")
    st.caption(
        "Anti-aliased display version of the binarization output. "
        "OCR and all metrics use the binary output above."
    )

ocr_texts: dict[str, str] = {}
if ocr_settings is not None and result.final_image is not None:
    st.subheader("OCR comparison")
    try:
        before = recognize(document.image, ocr_settings, ground_truth)
        after = recognize(result.final_image, ocr_settings, ground_truth)
    except OcrError as exc:
        st.error(f"OCR failed: {exc}")
    else:
        ocr_texts = {"input": before["text"], "restored": after["text"]}
        left, right = st.columns(2)
        for column, title, record in ((left, "Input", before), (right, "Restored", after)):
            column.markdown(f"**{title}** · {record['runtime_ms']:.0f} ms")
            column.text_area(title, record["text"], height=240, label_visibility="collapsed")
            if "cer" in record:
                column.metric("CER", f"{record['cer']:.3f}" if record["cer"] is not None else "undefined")
                column.metric("WER", f"{record['wer']:.3f}" if record["wer"] is not None else "undefined")
        if not ground_truth.strip():
            st.caption("No ground truth supplied: recognized text is shown without an accuracy claim.")

downloads = st.columns(3)
if result.final_image is not None:
    downloads[0].download_button(
        "Download final image (PNG)", png_bytes(result.final_image),
        file_name=f"{variant_name}_final.png", mime="image/png",
    )
if smooth_image is not None:
    downloads[1].download_button(
        "Download smoothed image (PNG)", png_bytes(smooth_image),
        file_name=f"{variant_name}_smooth.png", mime="image/png",
    )
downloads[2].download_button(
    "Download all stage outputs (ZIP)", outputs_zip(result, ocr_texts),
    file_name=f"{variant_name}_outputs.zip", mime="application/zip",
)

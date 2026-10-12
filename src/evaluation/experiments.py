"""Manifest-level experiment execution with explicit failures and traceable records."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import traceback
from typing import Any, Sequence

from src.core.image_io import load_rgb_image
from src.dataset.jpeg_parser import extract_image_metadata
from src.evaluation.comparison import (
    STAGE_CONTRASTS,
    DocumentScore,
    comparison_table,
    interaction_terms,
    stage_contrast,
)
from src.evaluation.document_evaluation import (
    ORIGINAL_REFERENCE,
    TRANSMISSION_BASELINE,
    compare_to_references,
    evaluate_image,
)
from src.evaluation.ocr import CommandRunner
from src.evaluation.ocr_config import OcrSettings
from src.pipeline.classical import save_run
from src.pipeline.runner import (
    ClassicalPipelineConfig,
    LearnedStages,
    StageCache,
    Variant,
    json_compatible,
    run_variants,
)


@dataclass(frozen=True, slots=True)
class BootstrapSettings:
    resamples: int
    confidence: float
    seed: int


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_compatible(value), indent=2, sort_keys=True) + "\n", encoding="utf-8")


def run_experiment(
    records: Sequence[dict[str, str]],
    config: ClassicalPipelineConfig,
    variants: Sequence[Variant],
    output_dir: str | Path,
    *,
    base_dir: str | Path,
    ocr: OcrSettings | None,
    bootstrap: BootstrapSettings | None,
    learned: LearnedStages | None = None,
    runner: CommandRunner = subprocess.run,
) -> dict[str, Any]:
    """Run every variant on every record, then OCR-score them when OCR is configured.

    A failed document or variant is recorded with its reason and the run moves
    on; nothing is substituted under the failed variant's label.
    """

    output = Path(output_dir)
    root = Path(base_dir)
    variant_names = [variant.name for variant in variants]
    scores: dict[str, list[DocumentScore]] = {name: [] for name in variant_names}
    reference_scores: dict[str, list[DocumentScore]] = {
        ORIGINAL_REFERENCE: [], TRANSMISSION_BASELINE: []
    }
    failures: Counter[str] = Counter()
    document_errors: dict[str, str] = {}
    cache_hits = cache_misses = 0

    for record in records:
        document_id = record["document_id"].strip()
        group_id = record["source_group_id"].strip()
        document_dir = output / document_id
        try:
            transmitted_path = root / record["transmitted_path"].strip()
            transmitted = load_rgb_image(transmitted_path)
            metadata = extract_image_metadata(transmitted_path)
            cache = StageCache()
            results = run_variants(
                document_id, transmitted, metadata, config, list(variants),
                learned=learned, cache=cache,
            )
            cache_hits += cache.hits
            cache_misses += cache.misses
            for name, result in results.items():
                save_run(result, config, document_dir / name, overwrite=True)
                if not result.succeeded:
                    failures[name] += 1

            document_metrics: dict[str, Any] = {
                "document_id": document_id,
                "source_group_id": group_id,
                "variants": {
                    name: {"succeeded": result.succeeded, "failure_reason": result.failure_reason}
                    for name, result in results.items()
                },
            }
            if ocr is not None:
                reference_text = (root / record["transcript_path"].strip()).read_text(encoding="utf-8")
                original = load_rgb_image(root / record["original_path"].strip())
                references = {
                    ORIGINAL_REFERENCE: evaluate_image(
                        document_id, ORIGINAL_REFERENCE, original, reference_text,
                        ocr.tesseract, ocr.normalization, runner=runner,
                    ),
                    TRANSMISSION_BASELINE: evaluate_image(
                        document_id, TRANSMISSION_BASELINE, transmitted, reference_text,
                        ocr.tesseract, ocr.normalization, runner=runner,
                    ),
                }
                for name, evaluation in references.items():
                    reference_scores[name].append(
                        DocumentScore(document_id, group_id, evaluation.cer, evaluation.wer, None, None)
                    )
                document_metrics["references"] = {
                    name: evaluation.to_dict() for name, evaluation in references.items()
                }
                document_metrics["ocr"] = {}
                for name, result in results.items():
                    if not result.succeeded or result.final_image is None:
                        continue
                    evaluation = evaluate_image(
                        document_id, name, result.final_image, reference_text,
                        ocr.tesseract, ocr.normalization, runner=runner,
                    )
                    comparison = compare_to_references(
                        references[ORIGINAL_REFERENCE].cer,
                        references[TRANSMISSION_BASELINE].cer,
                        evaluation.cer,
                    )
                    runtime = sum(stage.runtime_ms for stage in result.stages.values())
                    scores[name].append(
                        DocumentScore(
                            document_id, group_id, evaluation.cer, evaluation.wer,
                            comparison.recovery, runtime,
                        )
                    )
                    document_metrics["ocr"][name] = {
                        "evaluation": evaluation.to_dict(),
                        "comparison": comparison.to_dict(),
                        "pipeline_runtime_ms": runtime,
                    }
                    (document_dir / name / "ocr_restored.txt").write_text(
                        evaluation.metadata["raw_predicted_text"], encoding="utf-8"
                    )
            _write_json(document_dir / "metrics.json", document_metrics)
        except Exception as exc:  # one document must not stop the others
            document_errors[document_id] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    summary: dict[str, Any] = {
        "document_count": len(records),
        "document_errors": document_errors,
        "variants": variant_names,
        "variant_failures": {name: failures[name] for name in variant_names},
        "stage_cache": {"hits": cache_hits, "misses": cache_misses},
        "configuration_purpose": config.purpose,
        "ocr_configured": ocr is not None,
    }
    if ocr is not None:
        summary["comparison_table"] = comparison_table(
            {**reference_scores, **scores},
            [ORIGINAL_REFERENCE, TRANSMISSION_BASELINE, *variant_names],
            failures=failures,
        )
        if bootstrap is None:
            summary["stage_contrasts"] = "not_computed_bootstrap_settings_missing"
        else:
            summary["stage_contrasts"] = {
                label: stage_contrast(
                    scores, reference, alternative,
                    resamples=bootstrap.resamples, confidence=bootstrap.confidence,
                    seed=bootstrap.seed,
                ).to_dict()
                for label, (reference, alternative) in STAGE_CONTRASTS.items()
                if reference in scores and alternative in scores
            }
        interaction = interaction_terms(scores)
        summary["interaction"] = {
            "document_count": len(interaction),
            "per_document": interaction,
        }
    _write_json(output / "summary.json", summary)
    return summary

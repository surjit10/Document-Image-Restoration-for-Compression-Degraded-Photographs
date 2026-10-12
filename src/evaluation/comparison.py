"""Stage-wise contrasts, learned-stage interaction, and the comparison table."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from src.evaluation.metrics import ErrorRateResult
from src.evaluation.recovery import RecoveryResult
from src.evaluation.statistics import (
    BootstrapInterval,
    paired_bootstrap_interval,
    summarize_error_rates,
    summarize_recovery,
)


# Each contrast replaces one stage while the other stage is held fixed.
STAGE_CONTRASTS: dict[str, tuple[str, str]] = {
    "stage3_effect_with_classical_stage4": ("C0", "C3"),
    "stage3_effect_with_learned_stage4": ("C4", "C34"),
    "stage4_effect_with_classical_stage3": ("C0", "C4"),
    "stage4_effect_with_learned_stage3": ("C3", "C34"),
}


@dataclass(frozen=True, slots=True)
class DocumentScore:
    """One document's valid result for one configuration."""

    document_id: str
    source_group_id: str
    cer: ErrorRateResult
    wer: ErrorRateResult
    recovery: RecoveryResult | None
    runtime_ms: float | None


@dataclass(frozen=True, slots=True)
class ContrastResult:
    reference: str
    alternative: str
    paired_count: int
    excluded_count: int
    mean_cer_difference: float | None
    interval: BootstrapInterval | None
    status: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _cer_by_document(scores: Sequence[DocumentScore]) -> dict[str, tuple[float, str]]:
    return {
        score.document_id: (score.cer.value, score.source_group_id)
        for score in scores
        if score.cer.value is not None
    }


def stage_contrast(
    scores: Mapping[str, Sequence[DocumentScore]],
    reference: str,
    alternative: str,
    *,
    resamples: int,
    confidence: float,
    seed: int,
) -> ContrastResult:
    """Paired CER difference ``alternative - reference``; negative favours the alternative."""

    first = _cer_by_document(scores.get(reference, ()))
    second = _cer_by_document(scores.get(alternative, ()))
    all_documents = {score.document_id for name in (reference, alternative) for score in scores.get(name, ())}
    paired = sorted(set(first) & set(second))
    excluded = len(all_documents) - len(paired)
    if not paired:
        return ContrastResult(
            reference, alternative, 0, excluded, None, None, "unavailable_no_paired_documents"
        )
    differences = [second[document][0] - first[document][0] for document in paired]
    interval = paired_bootstrap_interval(
        differences,
        resamples=resamples,
        confidence=confidence,
        seed=seed,
        groups=[first[document][1] for document in paired],
    )
    return ContrastResult(
        reference, alternative, len(paired), excluded,
        float(np.mean(differences)), interval, "defined",
    )


def interaction_terms(scores: Mapping[str, Sequence[DocumentScore]]) -> dict[str, float]:
    """Per-document I = CER(C34) - CER(C3) - CER(C4) + CER(C0) where all four are valid."""

    by_configuration = {
        name: _cer_by_document(scores.get(name, ())) for name in ("C0", "C3", "C4", "C34")
    }
    common = set.intersection(*(set(values) for values in by_configuration.values()))
    return {
        document: by_configuration["C34"][document][0]
        - by_configuration["C3"][document][0]
        - by_configuration["C4"][document][0]
        + by_configuration["C0"][document][0]
        for document in sorted(common)
    }


def comparison_table(
    scores: Mapping[str, Sequence[DocumentScore]],
    configurations: Sequence[str],
    *,
    failures: Mapping[str, int],
) -> list[dict[str, Any]]:
    """One row per configuration; missing results are explicit, never placeholders."""

    rows: list[dict[str, Any]] = []
    for name in configurations:
        configuration_scores = list(scores.get(name, ()))
        failed = int(failures.get(name, 0))
        if not configuration_scores:
            rows.append(
                {"configuration": name, "status": "unavailable_no_valid_results",
                 "document_count": 0, "failed_count": failed}
            )
            continue
        cer = summarize_error_rates([score.cer for score in configuration_scores])
        wer = summarize_error_rates([score.wer for score in configuration_scores])
        recoveries = [score.recovery for score in configuration_scores if score.recovery is not None]
        runtimes = [score.runtime_ms for score in configuration_scores if score.runtime_ms is not None]
        rows.append(
            {
                "configuration": name,
                "status": "available",
                "document_count": len(configuration_scores),
                "failed_count": failed,
                "cer": cer.to_dict(),
                "wer": wer.to_dict(),
                "recovery": summarize_recovery(recoveries).to_dict() if recoveries else None,
                "median_runtime_ms": float(np.median(runtimes)) if runtimes else None,
            }
        )
    return rows

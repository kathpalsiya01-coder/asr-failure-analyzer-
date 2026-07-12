"""
Fusion node for the ASR Failure Pattern Analyzer.

Combines WER, (1 - confidence), and cause-based weight into a single fused failure
severity score per engine, then averages across engines for the overall fused_score.

Formula: fused_score = 0.5 * WER + 0.3 * (1 - confidence) + 0.2 * cause_weight
"""

from typing import Any

from src.config import (
    CAUSE_SEVERITY_MAP,
    CONFIDENCE_INVERSE_WEIGHT,
    WER_WEIGHT,
    CAUSE_WEIGHT,
)
from src.state import PipelineState


def _get_cause_weight(cause: str) -> float:
    """Get the severity weight for a given failure cause.

    Args:
        cause: The failure cause string.

    Returns:
        The severity weight (0.0 to 1.0).
    """
    return CAUSE_SEVERITY_MAP.get(cause, 0.3)


def _compute_engine_fused_score(
    wer_score: float,
    confidence: float,
    cause: str,
) -> float:
    """Compute the fused failure severity score for a single engine.

    Args:
        wer_score: Word Error Rate (0.0 to 1.0).
        confidence: STT confidence score (0.0 to 1.0).
        cause: Diagnosed failure cause string.

    Returns:
        Fused severity score (0.0 to 1.0).
    """
    cause_weight = _get_cause_weight(cause)
    fused = (
        WER_WEIGHT * wer_score
        + CONFIDENCE_INVERSE_WEIGHT * (1.0 - confidence)
        + CAUSE_WEIGHT * cause_weight
    )
    return min(1.0, max(0.0, fused))


def fusion_node(state: PipelineState) -> dict[str, Any]:
    """Compute fused failure severity scores per engine and overall.

    Args:
        state: The current pipeline state containing wer_scores, confidences,
               and failure_diagnosis.

    Returns:
        Dictionary with key 'fused_score' to update the state.
    """
    wer_scores = state["wer_scores"]
    confidences = state["confidences"]
    failure_diagnosis = state["failure_diagnosis"]

    engine_scores: list[float] = []

    for engine_name in wer_scores:
        wer_score = wer_scores.get(engine_name, 1.0)
        confidence = confidences.get(engine_name, 0.0)
        diagnosis = failure_diagnosis.get(engine_name, {"cause": "other"})
        cause = diagnosis.get("cause", "other")

        fused = _compute_engine_fused_score(wer_score, confidence, cause)
        engine_scores.append(fused)

    # Average across all engines for the overall fused score
    if engine_scores:
        overall_fused = sum(engine_scores) / len(engine_scores)
    else:
        overall_fused = 0.0

    return {"fused_score": overall_fused}
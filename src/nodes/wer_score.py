"""
WER computation node for the ASR Failure Pattern Analyzer.

Uses jiwer to compute Word Error Rate and word-level diffs per STT engine.
Skips engines where the transcript starts with '[ERROR' (indicating a transcription failure).
"""

from typing import Any

from jiwer import process_words, wer

from src.state import PipelineState


def _compute_wer(reference: str, hypothesis: str) -> tuple[float, list[str]]:
    """Compute WER and word-level diff between reference and hypothesis.

    Args:
        reference: The ground-truth transcript.
        hypothesis: The STT engine's output transcript.

    Returns:
        Tuple of (wer_score, word_level_diffs_list).
    """
    score = wer(reference, hypothesis)
    output = process_words(reference, hypothesis)
    diffs: list[str] = output.hypotheses  # type: ignore[attr-defined]
    return score, diffs


def wer_node(state: PipelineState) -> dict[str, Any]:
    """Compute WER scores and word-level diffs for each STT engine.

    Skips engines whose transcript starts with '[ERROR' and assigns a WER of 1.0.

    Args:
        state: The current pipeline state containing transcripts and ground_truth.

    Returns:
        Dictionary with keys 'wer_scores' and 'diffs' to update the state.
    """
    ground_truth = state["ground_truth"]
    transcripts = state["transcripts"]
    wer_scores: dict[str, float] = {}
    diffs: dict[str, list[str]] = {}

    for engine_name, transcript in transcripts.items():
        if transcript.startswith("[ERROR"):
            wer_scores[engine_name] = 1.0
            diffs[engine_name] = ["[ERROR]"]
        else:
            score, word_diffs = _compute_wer(ground_truth, transcript)
            wer_scores[engine_name] = score
            diffs[engine_name] = word_diffs

    return {"wer_scores": wer_scores, "diffs": diffs}
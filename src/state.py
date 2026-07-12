"""
Pipeline state definition for the ASR Failure Pattern Analyzer.

Defines the PipelineState TypedDict that flows through the LangGraph StateGraph.
"""

from typing import TypedDict


class PipelineState(TypedDict):
    """State schema for the ASR failure analysis pipeline.

    Attributes:
        audio_path: Path to the audio file being processed.
        ground_truth: The ground-truth transcript for the audio clip.
        metadata: Dictionary containing language_mix, noise_level, and accent.
        transcripts: Per-engine STT output transcripts.
        confidences: Per-engine confidence scores from STT.
        wer_scores: Per-engine Word Error Rate scores.
        diffs: Per-engine word-level diff lists from jiwer.
        failure_diagnosis: Per-engine LLM failure diagnosis results.
        fused_score: Combined failure severity score (0.0 to 1.0).
        retry_count: Number of retries performed (capped at 1).
    """

    audio_path: str
    ground_truth: str
    metadata: dict[str, str]
    transcripts: dict[str, str]
    confidences: dict[str, float]
    wer_scores: dict[str, float]
    diffs: dict[str, list[str]]
    failure_diagnosis: dict[str, dict]
    fused_score: float
    retry_count: int
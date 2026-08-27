"""
Pipeline state definition for the ASR Failure Pattern Analyzer.

Defines the PipelineState TypedDict that flows through the LangGraph StateGraph.
"""

from typing import TypedDict


class PipelineState(TypedDict):
    """State schema for the ASR failure analysis pipeline.
    ... (existing docstring, add two lines below "retry_count"):
        narration_text: Human-readable summary of the failure diagnosis, ready for TTS.
        narration_audio_path: Path to the synthesized audio file (WAV) of the narration.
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
    narration_text: str
    narration_audio_path: str
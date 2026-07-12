"""
Transcription node for the ASR Failure Pattern Analyzer.

Runs all three STT engines on a single audio clip:
1. Groq whisper-large-v3-turbo (cloud)
2. faster-whisper tiny (local)
3. faster-whisper base (local)

Handles exceptions per engine so one failure doesn't crash the pipeline.
"""

import io
from typing import Any

from groq import Groq

from src.config import (
    GROQ_API_KEY,
    GROQ_STT_MODEL,
    FASTER_WHISPER_TINY_MODEL,
    FASTER_WHISPER_BASE_MODEL,
)
from src.state import PipelineState


def _transcribe_groq(audio_path: str) -> tuple[str, float]:
    """Transcribe audio using Groq's whisper-large-v3-turbo.

    Args:
        audio_path: Path to the audio file.

    Returns:
        Tuple of (transcript, confidence_score).

    Raises:
        RuntimeError: If the Groq API call fails.
    """
    client = Groq(api_key=GROQ_API_KEY)
    with open(audio_path, "rb") as f:
        audio_data = f.read()

    audio_file = io.BytesIO(audio_data)
    audio_file.name = audio_path

    response = client.audio.transcriptions.create(
        model=GROQ_STT_MODEL,
        file=audio_file,
        response_format="json",
    )

    transcript = response.text
    # Groq does not return per-word confidence; use a default of 0.9
    confidence = 0.9
    return transcript, confidence


def _transcribe_faster_whisper(audio_path: str, model_size: str) -> tuple[str, float]:
    """Transcribe audio using a local faster-whisper model.

    Args:
        audio_path: Path to the audio file.
        model_size: Model size string (e.g. "tiny", "base").

    Returns:
        Tuple of (transcript, average_confidence).
    """
    from faster_whisper import WhisperModel  # type: ignore[import-untyped]

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, info = model.transcribe(audio_path, beam_size=5)

    transcript_parts: list[str] = []
    confidences: list[float] = []
    for segment in segments:
        transcript_parts.append(segment.text.strip())
        confidences.append(segment.avg_logprob)

    transcript = " ".join(transcript_parts)
    # Convert average logprob to a 0-1 confidence score
    # Typical logprobs range from -1.0 (good) to -5.0 (poor)
    avg_logprob = sum(confidences) / len(confidences) if confidences else -5.0
    confidence = max(0.0, min(1.0, 1.0 - (abs(avg_logprob) / 5.0)))
    return transcript, confidence


def transcribe_node(state: PipelineState) -> dict[str, Any]:
    """Run all STT engines on the audio clip and populate transcripts + confidences.

    Args:
        state: The current pipeline state containing audio_path.

    Returns:
        Dictionary with keys 'transcripts' and 'confidences' to update the state.
    """
    audio_path = state["audio_path"]
    transcripts: dict[str, str] = {}
    confidences: dict[str, float] = {}

    # 1. Groq whisper-large-v3-turbo
    try:
        transcript, confidence = _transcribe_groq(audio_path)
        transcripts["groq_whisper_large"] = transcript
        confidences["groq_whisper_large"] = confidence
    except Exception as e:
        transcripts["groq_whisper_large"] = f"[ERROR: {e}]"
        confidences["groq_whisper_large"] = 0.0

    # 2. faster-whisper tiny
    try:
        transcript, confidence = _transcribe_faster_whisper(
            audio_path, FASTER_WHISPER_TINY_MODEL
        )
        transcripts["faster_whisper_tiny"] = transcript
        confidences["faster_whisper_tiny"] = confidence
    except Exception as e:
        transcripts["faster_whisper_tiny"] = f"[ERROR: {e}]"
        confidences["faster_whisper_tiny"] = 0.0

    # 3. faster-whisper base
    try:
        transcript, confidence = _transcribe_faster_whisper(
            audio_path, FASTER_WHISPER_BASE_MODEL
        )
        transcripts["faster_whisper_base"] = transcript
        confidences["faster_whisper_base"] = confidence
    except Exception as e:
        transcripts["faster_whisper_base"] = f"[ERROR: {e}]"
        confidences["faster_whisper_base"] = 0.0

    return {"transcripts": transcripts, "confidences": confidences}
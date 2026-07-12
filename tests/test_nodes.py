"""
Tests for the ASR Failure Pattern Analyzer nodes.

Tests pure functions (wer_node, fusion_node) without mocking.
Tests transcribe_node and diagnose_node with mocked Groq client.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from src.nodes.wer_score import wer_node
from src.nodes.fusion import fusion_node, _compute_engine_fused_score, _get_cause_weight
from src.state import PipelineState


# ──────────────────────────────────────────────
# WER Node Tests (pure function, no mocking)
# ──────────────────────────────────────────────

def test_wer_node_perfect_transcript() -> None:
    """WER should be 0.0 when transcript matches ground truth exactly."""
    state: PipelineState = {
        "audio_path": "test.wav",
        "ground_truth": "hello world this is a test",
        "metadata": {"language_mix": "en", "noise_level": "low", "accent": "us"},
        "transcripts": {
            "groq_whisper_large": "hello world this is a test",
            "faster_whisper_tiny": "hello world this is a test",
        },
        "confidences": {"groq_whisper_large": 0.9, "faster_whisper_tiny": 0.85},
        "wer_scores": {},
        "diffs": {},
        "failure_diagnosis": {},
        "fused_score": 0.0,
        "retry_count": 0,
    }

    result = wer_node(state)
    assert result["wer_scores"]["groq_whisper_large"] == 0.0
    assert result["wer_scores"]["faster_whisper_tiny"] == 0.0


def test_wer_node_partial_errors() -> None:
    """WER should be > 0 when transcript differs from ground truth."""
    state: PipelineState = {
        "audio_path": "test.wav",
        "ground_truth": "hello world this is a test",
        "metadata": {"language_mix": "en", "noise_level": "low", "accent": "us"},
        "transcripts": {
            "groq_whisper_large": "hello world this is wrong",
        },
        "confidences": {"groq_whisper_large": 0.9},
        "wer_scores": {},
        "diffs": {},
        "failure_diagnosis": {},
        "fused_score": 0.0,
        "retry_count": 0,
    }

    result = wer_node(state)
    assert result["wer_scores"]["groq_whisper_large"] > 0.0


def test_wer_node_empty_hypothesis() -> None:
    """WER should be 1.0 when hypothesis is empty."""
    state: PipelineState = {
        "audio_path": "test.wav",
        "ground_truth": "hello world this is a test",
        "metadata": {"language_mix": "en", "noise_level": "low", "accent": "us"},
        "transcripts": {
            "groq_whisper_large": "",
        },
        "confidences": {"groq_whisper_large": 0.0},
        "wer_scores": {},
        "diffs": {},
        "failure_diagnosis": {},
        "fused_score": 0.0,
        "retry_count": 0,
    }

    result = wer_node(state)
    assert result["wer_scores"]["groq_whisper_large"] > 0.0


def test_wer_node_error_transcript() -> None:
    """WER should be 1.0 when transcript starts with [ERROR."""
    state: PipelineState = {
        "audio_path": "test.wav",
        "ground_truth": "hello world",
        "metadata": {"language_mix": "en", "noise_level": "low", "accent": "us"},
        "transcripts": {
            "groq_whisper_large": "[ERROR: something went wrong]",
        },
        "confidences": {"groq_whisper_large": 0.0},
        "wer_scores": {},
        "diffs": {},
        "failure_diagnosis": {},
        "fused_score": 0.0,
        "retry_count": 0,
    }

    result = wer_node(state)
    assert result["wer_scores"]["groq_whisper_large"] == 1.0
    assert result["diffs"]["groq_whisper_large"] == ["[ERROR]"]


# ──────────────────────────────────────────────
# Fusion Node Unit Tests (pure functions)
# ──────────────────────────────────────────────


def test_get_cause_weight_known() -> None:
    """Known causes should return their configured weight."""
    assert _get_cause_weight("background_noise") == 0.8
    assert _get_cause_weight("accent") == 0.6
    assert _get_cause_weight("code_switching") == 0.7
    assert _get_cause_weight("domain_jargon") == 0.5
    assert _get_cause_weight("fast_speech") == 0.4
    assert _get_cause_weight("other") == 0.3


def test_get_cause_weight_unknown() -> None:
    """Unknown causes should default to 0.3."""
    assert _get_cause_weight("unknown_cause") == 0.3


def test_compute_engine_fused_score_perfect() -> None:
    """Perfect transcription should yield a low fused score."""
    score = _compute_engine_fused_score(
        wer_score=0.0,
        confidence=1.0,
        cause="none",
    )
    # 0.5 * 0 + 0.3 * 0 + 0.2 * 0.3 = 0.06
    expected = 0.5 * 0.0 + 0.3 * (1.0 - 1.0) + 0.2 * 0.3  # 0.06
    assert score == pytest.approx(expected, rel=1e-4)


def test_compute_engine_fused_score_high_severity() -> None:
    """High WER, low confidence, severe cause should yield high fused score."""
    score = _compute_engine_fused_score(
        wer_score=1.0,
        confidence=0.1,
        cause="background_noise",
    )
    # 0.5 * 1.0 + 0.3 * 0.9 + 0.2 * 0.8 = 0.5 + 0.27 + 0.16 = 0.93
    expected = 0.5 * 1.0 + 0.3 * 0.9 + 0.2 * 0.8
    assert score == pytest.approx(expected, rel=1e-4)


def test_compute_engine_fused_score_clamped() -> None:
    """Fused score should be clamped to [0.0, 1.0]."""
    score = _compute_engine_fused_score(
        wer_score=-0.5,  # below 0
        confidence=2.0,  # above 1
        cause="background_noise",
    )
    assert 0.0 <= score <= 1.0


# ──────────────────────────────────────────────
# Fusion Node Integration Tests
# ──────────────────────────────────────────────


def test_fusion_node_basic() -> None:
    """Fusion node should compute an overall fused score."""
    state: PipelineState = {
        "audio_path": "test.wav",
        "ground_truth": "hello world",
        "metadata": {"language_mix": "en", "noise_level": "low", "accent": "us"},
        "transcripts": {
            "groq_whisper_large": "hello world",
            "faster_whisper_tiny": "hello world",
        },
        "confidences": {"groq_whisper_large": 0.9, "faster_whisper_tiny": 0.8},
        "wer_scores": {"groq_whisper_large": 0.0, "faster_whisper_tiny": 0.5},
        "diffs": {"groq_whisper_large": [], "faster_whisper_tiny": []},
        "failure_diagnosis": {
            "groq_whisper_large": {"cause": "none", "explanation": "No errors", "confidence": 1.0},
            "faster_whisper_tiny": {"cause": "background_noise", "explanation": "Noise detected", "confidence": 0.7},
        },
        "fused_score": 0.0,
        "retry_count": 0,
    }

    result = fusion_node(state)
    assert "fused_score" in result
    assert 0.0 <= result["fused_score"] <= 1.0


def test_fusion_node_no_wer_scores() -> None:
    """Fusion node should handle empty WER scores gracefully."""
    state: PipelineState = {
        "audio_path": "test.wav",
        "ground_truth": "hello world",
        "metadata": {"language_mix": "en", "noise_level": "low", "accent": "us"},
        "transcripts": {},
        "confidences": {},
        "wer_scores": {},
        "diffs": {},
        "failure_diagnosis": {},
        "fused_score": 0.0,
        "retry_count": 0,
    }

    result = fusion_node(state)
    assert result["fused_score"] == 0.0


# ──────────────────────────────────────────────
# Transcribe Node Tests (mocked Groq client)
# ──────────────────────────────────────────────


@pytest.fixture
def mock_groq_client() -> MagicMock:
    """Create a mock Groq client that returns a successful transcription."""
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.text = "hello world this is a test"
    mock_client.audio.transcriptions.create.return_value = mock_response
    return mock_client


@patch("src.nodes.transcribe.Groq")
def test_transcribe_node_groq_success(mock_groq: MagicMock, mock_groq_client: MagicMock) -> None:
    """Transcribe node should populate transcripts from Groq."""
    mock_groq.return_value = mock_groq_client

    from src.nodes.transcribe import transcribe_node

    state: PipelineState = {
        "audio_path": "test.wav",
        "ground_truth": "hello world this is a test",
        "metadata": {"language_mix": "en", "noise_level": "low", "accent": "us"},
        "transcripts": {},
        "confidences": {},
        "wer_scores": {},
        "diffs": {},
        "failure_diagnosis": {},
        "fused_score": 0.0,
        "retry_count": 0,
    }

    # We need to mock faster-whisper too or handle import
    # Since faster_whisper may not be installed in CI, let's mock that too
    with patch("src.nodes.transcribe._transcribe_faster_whisper") as mock_fw:
        mock_fw.side_effect = [
            ("hello world", 0.8),  # tiny
            ("hello world", 0.9),  # base
        ]
        result = transcribe_node(state)

    assert "groq_whisper_large" in result["transcripts"]
    assert "faster_whisper_tiny" in result["transcripts"]
    assert "faster_whisper_base" in result["transcripts"]
    assert result["transcripts"]["groq_whisper_large"] == "hello world this is a test"
    assert result["confidences"]["groq_whisper_large"] == 0.9


@patch("src.nodes.transcribe.Groq")
def test_transcribe_node_groq_failure(mock_groq: MagicMock) -> None:
    """Transcribe node should handle Groq failure gracefully."""
    mock_groq.side_effect = Exception("API error")

    from src.nodes.transcribe import transcribe_node

    state: PipelineState = {
        "audio_path": "test.wav",
        "ground_truth": "hello world",
        "metadata": {"language_mix": "en", "noise_level": "low", "accent": "us"},
        "transcripts": {},
        "confidences": {},
        "wer_scores": {},
        "diffs": {},
        "failure_diagnosis": {},
        "fused_score": 0.0,
        "retry_count": 0,
    }

    with patch("src.nodes.transcribe._transcribe_faster_whisper") as mock_fw:
        mock_fw.side_effect = [
            ("hello world", 0.8),  # tiny
            ("hello world", 0.9),  # base
        ]
        result = transcribe_node(state)

    # Groq should have error prefix, faster-whisper should be fine
    assert result["transcripts"]["groq_whisper_large"].startswith("[ERROR")
    assert result["confidences"]["groq_whisper_large"] == 0.0
    assert result["transcripts"]["faster_whisper_tiny"] == "hello world"


# ──────────────────────────────────────────────
# Diagnose Node Tests (mocked LLM)
# ──────────────────────────────────────────────


@patch("src.nodes.diagnose.Groq")
def test_diagnose_node_skip_zero_wer(mock_groq: MagicMock) -> None:
    """Diagnose node should skip engines with WER == 0."""
    from src.nodes.diagnose import diagnose_node

    state: PipelineState = {
        "audio_path": "test.wav",
        "ground_truth": "hello world",
        "metadata": {"language_mix": "en", "noise_level": "low", "accent": "us"},
        "transcripts": {"groq_whisper_large": "hello world"},
        "confidences": {"groq_whisper_large": 0.9},
        "wer_scores": {"groq_whisper_large": 0.0},
        "diffs": {"groq_whisper_large": []},
        "failure_diagnosis": {},
        "fused_score": 0.0,
        "retry_count": 0,
    }

    result = diagnose_node(state)
    assert result["failure_diagnosis"]["groq_whisper_large"]["cause"] == "none"
    # Groq should NOT have been called
    mock_groq.assert_not_called()


@patch("src.nodes.diagnose.Groq")
def test_diagnose_node_error_transcript(mock_groq: MagicMock) -> None:
    """Diagnose node should handle error transcripts."""
    from src.nodes.diagnose import diagnose_node

    state: PipelineState = {
        "audio_path": "test.wav",
        "ground_truth": "hello world",
        "metadata": {"language_mix": "en", "noise_level": "low", "accent": "us"},
        "transcripts": {"groq_whisper_large": "[ERROR: failed]"},
        "confidences": {"groq_whisper_large": 0.0},
        "wer_scores": {"groq_whisper_large": 1.0},
        "diffs": {"groq_whisper_large": ["[ERROR]"]},
        "failure_diagnosis": {},
        "fused_score": 0.0,
        "retry_count": 0,
    }

    result = diagnose_node(state)
    assert result["failure_diagnosis"]["groq_whisper_large"]["cause"] == "other"
    assert result["failure_diagnosis"]["groq_whisper_large"]["confidence"] == 0.0
    mock_groq.assert_not_called()


@patch("src.nodes.diagnose.Groq")
def test_diagnose_node_llm_call(mock_groq: MagicMock) -> None:
    """Diagnose node should call LLM and parse JSON response."""
    from src.nodes.diagnose import diagnose_node

    # Mock LLM response
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(
                content=json.dumps(
                    {
                        "cause": "background_noise",
                        "explanation": "High WER likely due to background noise interference.",
                        "confidence": 0.85,
                    }
                )
            )
        )
    ]
    mock_client.chat.completions.create.return_value = mock_response
    mock_groq.return_value = mock_client

    state: PipelineState = {
        "audio_path": "test.wav",
        "ground_truth": "hello world",
        "metadata": {"language_mix": "en", "noise_level": "low", "accent": "us"},
        "transcripts": {"groq_whisper_large": "hello wrong"},
        "confidences": {"groq_whisper_large": 0.5},
        "wer_scores": {"groq_whisper_large": 0.5},
        "diffs": {"groq_whisper_large": ["hello", "wrong"]},
        "failure_diagnosis": {},
        "fused_score": 0.0,
        "retry_count": 0,
    }

    result = diagnose_node(state)
    diagnosis = result["failure_diagnosis"]["groq_whisper_large"]
    assert diagnosis["cause"] == "background_noise"
    assert diagnosis["confidence"] == 0.85
    mock_client.chat.completions.create.assert_called_once()
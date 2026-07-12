"""
Diagnosis node for the ASR Failure Pattern Analyzer.

For each STT engine with WER > 0, prompts Groq llama-3.3-70b-versatile to classify
the failure cause and provide a 1-sentence explanation with confidence, returned as JSON.
Skips engines with WER == 0 (no errors to diagnose).
"""

import json
from typing import Any

from groq import Groq

from src.config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS
from src.state import PipelineState

_DIAGNOSE_SYSTEM_PROMPT = """You are an ASR failure analysis expert. Given a ground-truth transcript and an STT engine's output transcript, classify the primary cause of transcription errors.

Respond with a JSON object containing:
- "cause": one of ["accent", "background_noise", "code_switching", "domain_jargon", "fast_speech", "other"]
- "explanation": a single sentence explaining why this cause is likely
- "confidence": a float between 0.0 and 1.0 indicating your confidence in this diagnosis

Only output the JSON object, no other text."""


def _build_diagnose_prompt(
    engine_name: str,
    ground_truth: str,
    hypothesis: str,
    wer_score: float,
) -> str:
    """Build the user prompt for the LLM diagnosis.

    Args:
        engine_name: Name of the STT engine.
        ground_truth: The ground-truth transcript.
        hypothesis: The STT engine's output transcript.
        wer_score: The computed WER score.

    Returns:
        The formatted prompt string.
    """
    return f"""Engine: {engine_name}
Ground truth: "{ground_truth}"
STT output: "{hypothesis}"
WER: {wer_score:.3f}

Classify the primary failure cause as a JSON object."""


def _parse_diagnosis(raw: str) -> dict[str, Any]:
    """Parse the LLM response into a diagnosis dict.

    Args:
        raw: Raw JSON string from the LLM.

    Returns:
        Parsed diagnosis dictionary with keys 'cause', 'explanation', 'confidence'.
    """
    cleaned = raw.strip()
    # Remove markdown code fences if present
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        cleaned = cleaned.rsplit("\n", 1)[0]
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        result = json.loads(cleaned)
    except json.JSONDecodeError:
        return {
            "cause": "other",
            "explanation": "Failed to parse LLM diagnosis response.",
            "confidence": 0.0,
        }

    # Validate required keys
    cause = result.get("cause", "other")
    valid_causes = {
        "accent",
        "background_noise",
        "code_switching",
        "domain_jargon",
        "fast_speech",
        "other",
    }
    if cause not in valid_causes:
        cause = "other"

    return {
        "cause": cause,
        "explanation": result.get("explanation", "No explanation provided."),
        "confidence": float(result.get("confidence", 0.0)),
    }


def diagnose_node(state: PipelineState) -> dict[str, Any]:
    """Diagnose failure causes for each STT engine with WER > 0.

    Args:
        state: The current pipeline state containing transcripts, ground_truth,
               and wer_scores.

    Returns:
        Dictionary with key 'failure_diagnosis' to update the state.
    """
    ground_truth = state["ground_truth"]
    transcripts = state["transcripts"]
    wer_scores = state["wer_scores"]
    failure_diagnosis: dict[str, dict] = {}

    client = Groq(api_key=GROQ_API_KEY)

    for engine_name in transcripts:
        wer_score = wer_scores.get(engine_name, 1.0)
        if wer_score == 0.0:
            # No errors to diagnose
            failure_diagnosis[engine_name] = {
                "cause": "none",
                "explanation": "No transcription errors detected.",
                "confidence": 1.0,
            }
            continue

        hypothesis = transcripts[engine_name]
        if hypothesis.startswith("[ERROR"):
            failure_diagnosis[engine_name] = {
                "cause": "other",
                "explanation": "Transcription engine failed entirely.",
                "confidence": 0.0,
            }
            continue

        prompt = _build_diagnose_prompt(
            engine_name, ground_truth, hypothesis, wer_score
        )

        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                messages=[
                    {"role": "system", "content": _DIAGNOSE_SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
                temperature=LLM_TEMPERATURE,
                max_tokens=LLM_MAX_TOKENS,
            )
            raw = response.choices[0].message.content or ""
            diagnosis = _parse_diagnosis(raw)
        except Exception as e:
            diagnosis = {
                "cause": "other",
                "explanation": f"LLM diagnosis failed: {e}",
                "confidence": 0.0,
            }

        failure_diagnosis[engine_name] = diagnosis

    return {"failure_diagnosis": failure_diagnosis}
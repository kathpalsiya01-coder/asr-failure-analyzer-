"""
Report node for the ASR Failure Pattern Analyzer.

Batch-level node that runs after all clips are processed. Uses the LLM to write a
3-4 sentence plain-English summary: which conditions cause the most failures,
best/worst engine, and one recommendation.
"""

import json
from typing import Any

from groq import Groq

from src.config import GROQ_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS
from src.state import PipelineState

_REPORT_SYSTEM_PROMPT = """You are an ASR failure analysis expert writing a concise executive summary.

Given aggregated results from multiple STT engines across audio clips, produce a 3-4 sentence plain-English summary covering:
1. Which conditions (language mix, noise level, accent) cause the most failures
2. Which STT engine performed best and which performed worst overall
3. One actionable recommendation to improve ASR accuracy

Only output the summary text, no additional formatting."""


def _build_report_prompt(all_results: list[dict[str, Any]]) -> str:
    """Build the user prompt for the LLM report.

    Args:
        all_results: List of pipeline state dictionaries for all processed clips.

    Returns:
        The formatted prompt string.
    """
    clips_summary: list[str] = []
    for i, result in enumerate(all_results, start=1):
        clips_summary.append(
            f"Clip {i}: audio_path={result['audio_path']}, "
            f"metadata={result['metadata']}, "
            f"wer_scores={result['wer_scores']}, "
            f"failure_diagnosis={result['failure_diagnosis']}, "
            f"fused_score={result['fused_score']:.3f}"
        )

    return "Aggregated ASR evaluation results:\n\n" + "\n".join(clips_summary)


def _compute_best_worst_engine(
    all_results: list[dict[str, Any]],
) -> tuple[str, str]:
    """Compute best and worst engine by average WER across all clips.

    Args:
        all_results: List of pipeline state dictionaries.

    Returns:
        Tuple of (best_engine, worst_engine).
    """
    from collections import defaultdict

    engine_wers: dict[str, list[float]] = defaultdict(list)

    for result in all_results:
        for engine, wer in result["wer_scores"].items():
            engine_wers[engine].append(wer)

    avg_wers = {
        engine: sum(scores) / len(scores) for engine, scores in engine_wers.items()
    }

    if not avg_wers:
        return "unknown", "unknown"

    best = min(avg_wers, key=avg_wers.get)  # type: ignore[arg-type]
    worst = max(avg_wers, key=avg_wers.get)  # type: ignore[arg-type]
    return best, worst


def report_node(all_results: list[dict[str, Any]]) -> str:
    """Generate a plain-English summary report across all processed clips.

    This node is NOT part of the per-clip StateGraph. It runs separately after
    the batch loop over all clips.

    Args:
        all_results: List of pipeline state dictionaries for all processed clips.

    Returns:
        A 3-4 sentence plain-English summary string.
    """
    if not all_results:
        return "No clips were processed."

    # Compute best/worst engine as a fallback
    best_engine, worst_engine = _compute_best_worst_engine(all_results)

    prompt = _build_report_prompt(all_results)

    client = Groq(api_key=GROQ_API_KEY)

    try:
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": _REPORT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=LLM_TEMPERATURE,
            max_tokens=LLM_MAX_TOKENS,
            reasoning_effort="low",
        )
        summary = response.choices[0].message.content or ""

        # Fallback in case the model still returns empty content
        # (e.g. reasoning tokens consumed the full budget)
        if not summary.strip():
            summary = (
                f"Best engine: {best_engine}. Worst engine: {worst_engine}. "
                "LLM returned an empty summary — try increasing LLM_MAX_TOKENS "
                "in config.py. Review the per-clip results in the dashboard for details."
            )
    except Exception as e:
        summary = (
            f"Best engine: {best_engine}. "
            f"Worst engine: {worst_engine}. "
            f"LLM report generation failed: {e}. "
            "Review the per-clip results in the dashboard for details."
        )

    return summary
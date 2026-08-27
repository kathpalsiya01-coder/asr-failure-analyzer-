"""
LangGraph StateGraph definition for the ASR Failure Pattern Analyzer.

Wires the pipeline nodes with a linear flow and a conditional retry edge:
transcribe_node -> wer_node -> diagnose_node -> fusion_node

Conditional retry: if fused_score is high-severity but WER is near-zero (contradiction),
loop back to diagnose_node once (capped at 1 retry).
"""

from typing import Any, Literal

from langgraph.graph import END, StateGraph

from src.config import FUSED_SEVERITY_THRESHOLD, MAX_RETRIES, WER_NEAR_ZERO_THRESHOLD
from src.nodes.diagnose import diagnose_node
from src.nodes.fusion import fusion_node
from src.nodes.transcribe import transcribe_node
from src.nodes.wer_score import wer_node
from src.nodes.narrate import narrate_node
from src.state import PipelineState

def _should_retry(state: PipelineState) -> Literal["diagnose_node", "narrate_node"]:
    """Decide whether to retry diagnosis based on fused_score vs WER contradiction.

    If fused_score >= threshold but all WER scores are near zero, that's a
    contradiction — retry diagnosis once.

    Args:
        state: The current pipeline state.

    Returns:
        "diagnose_node" if retry is needed, "narrate_node" otherwise.
    """
    if state["retry_count"] >= MAX_RETRIES:
        return "narrate_node"

    fused_score = state["fused_score"]
    wer_scores = state["wer_scores"]

    all_wer_near_zero = all(
        wer <= WER_NEAR_ZERO_THRESHOLD for wer in wer_scores.values()
    )

    if fused_score >= FUSED_SEVERITY_THRESHOLD and all_wer_near_zero:
        return "diagnose_node"

    return "narrate_node"


def build_pipeline() -> StateGraph:
    """Build and compile the LangGraph StateGraph pipeline.

    Returns:
        A compiled StateGraph ready for invocation.
    """
    workflow = StateGraph(PipelineState)

    # Add nodes
    workflow.add_node("transcribe_node", transcribe_node)
    workflow.add_node("wer_node", wer_node)
    workflow.add_node("diagnose_node", diagnose_node)
    workflow.add_node("fusion_node", fusion_node)
    workflow.add_node("narrate_node", narrate_node)

    # Set entry point
    workflow.set_entry_point("transcribe_node")

    # Add edges
    workflow.add_edge("transcribe_node", "wer_node")
    workflow.add_edge("wer_node", "diagnose_node")
    workflow.add_edge("diagnose_node", "fusion_node")

    # Conditional retry edge from fusion_node
    workflow.add_conditional_edges(
        "fusion_node",
        _should_retry,
        {
            "diagnose_node": "diagnose_node",
            "narrate_node": "narrate_node",
        },
    )

    workflow.add_edge("narrate_node", END)

    return workflow.compile()


def run_pipeline_on_clip(
    audio_path: str,
    ground_truth: str,
    metadata: dict[str, str],
) -> dict[str, Any]:
    """Run the full pipeline on a single audio clip.

    Args:
        audio_path: Path to the audio file.
        ground_truth: The ground-truth transcript.
        metadata: Dictionary with language_mix, noise_level, accent.

    Returns:
        The final pipeline state dictionary after processing.
    """
    app = build_pipeline()

    initial_state: PipelineState = {
        "audio_path": audio_path,
        "ground_truth": ground_truth,
        "metadata": metadata,
        "transcripts": {},
        "confidences": {},
        "wer_scores": {},
        "diffs": {},
        "failure_diagnosis": {},
        "fused_score": 0.0,
        "retry_count": 0,
        "narration_text": "",
        "narration_audio_path": ""
    }

    # LangGraph's invoke returns the final state
    final_state = app.invoke(initial_state)
    return final_state


def run_batch(
    clips: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """Run the pipeline on a batch of clips and generate a summary report.

    Args:
        clips: List of dicts, each with keys 'audio_path', 'ground_truth', 'metadata'.

    Returns:
        Tuple of (list of final state dicts per clip, summary report string).
    """
    from src.nodes.report import report_node

    all_results: list[dict[str, Any]] = []
    for clip in clips:
        result = run_pipeline_on_clip(
            audio_path=clip["audio_path"],
            ground_truth=clip["ground_truth"],
            metadata=clip["metadata"],
        )
        all_results.append(result)

    summary = report_node(all_results)
    return all_results, summary
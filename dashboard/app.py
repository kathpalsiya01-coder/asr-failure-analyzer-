"""
Streamlit dashboard for the ASR Failure Pattern Analyzer.

Provides:
- File/folder loader for audio clips and ground_truth.csv
- Bar chart of fused_score by language_mix
- Bar chart of fused_score by noise_level
- Clip-level drilldown table
- LLM-generated summary report text box
- st.cache_data to avoid re-calling APIs unnecessarily
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import csv
import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.graph import run_batch

st.set_page_config(
    page_title="ASR Failure Pattern Analyzer",
    page_icon="🎤",
    layout="wide",
)

st.title("🎤 ASR Failure Pattern Analyzer")
st.markdown(
    "Analyze audio clips across multiple STT engines, diagnose failure causes, "
    "and visualize patterns."
)


@st.cache_data
def load_ground_truth(csv_path: str) -> list[dict[str, Any]]:
    """Load ground truth data from CSV file.

    Args:
        csv_path: Path to ground_truth.csv.

    Returns:
        List of dicts with keys: clip_id, filepath, transcript, language_mix,
        noise_level, accent.
    """
    clips: list[dict[str, Any]] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            clips.append(row)
    return clips


@st.cache_data
def run_analysis(
    clips: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    """Run the full pipeline on a batch of clips.

    Args:
        clips: List of clip dicts with audio_path, ground_truth, metadata.

    Returns:
        Tuple of (results list, summary report string).
    """
    clip_inputs = []
    for clip in clips:
        clip_inputs.append(
            {
                "audio_path": clip["filepath"],
                "ground_truth": clip["transcript"],
                "metadata": {
                    "language_mix": clip.get("language_mix", "unknown"),
                    "noise_level": clip.get("noise_level", "unknown"),
                    "accent": clip.get("accent", "unknown"),
                },
            }
        )
    return run_batch(clip_inputs)


# Sidebar: data loading
st.sidebar.header("Data Loading")

data_dir = st.sidebar.text_input(
    "Data directory path",
    value=os.path.join(os.getcwd(), "data"),
)

csv_path = os.path.join(data_dir, "ground_truth.csv")

if not os.path.exists(csv_path):
    st.sidebar.warning(f"ground_truth.csv not found at {csv_path}")
    st.info("Please place your audio clips in the data/audio_clips/ folder and provide a ground_truth.csv file.")
    st.stop()

clips = load_ground_truth(csv_path)
st.sidebar.success(f"Loaded {len(clips)} clips from ground_truth.csv")

# Filter audio files that actually exist
valid_clips = []
for clip in clips:
    audio_path = clip["filepath"]
    if not os.path.isabs(audio_path):
        audio_path = os.path.join(data_dir, audio_path)
    if os.path.exists(audio_path):
        clip["filepath"] = audio_path
        valid_clips.append(clip)
    else:
        st.sidebar.warning(f"Audio file not found: {audio_path}")

if not valid_clips:
    st.error("No valid audio files found. Check the file paths in ground_truth.csv.")
    st.stop()

st.sidebar.info(f"{len(valid_clips)}/{len(clips)} audio files found and ready.")

# Run analysis button
if st.sidebar.button("Run Analysis", type="primary"):
    with st.spinner("Processing audio clips through all STT engines..."):
        results, summary = run_analysis(valid_clips)

    st.session_state["results"] = results
    st.session_state["summary"] = summary
    st.sidebar.success("Analysis complete!")

# Display results if available
if "results" in st.session_state and st.session_state["results"]:
    results = st.session_state["results"]
    summary = st.session_state.get("summary", "")

    # Build a DataFrame for visualization
    rows: list[dict[str, Any]] = []
    for result in results:
        row = {
            "audio_path": result["audio_path"],
            "language_mix": result["metadata"].get("language_mix", "unknown"),
            "noise_level": result["metadata"].get("noise_level", "unknown"),
            "accent": result["metadata"].get("accent", "unknown"),
            "fused_score": result["fused_score"],
        }
        # Add per-engine WER scores
        for engine, wer in result["wer_scores"].items():
            row[f"wer_{engine}"] = wer
        # Add per-engine diagnosis
        for engine, diag in result["failure_diagnosis"].items():
            row[f"cause_{engine}"] = diag.get("cause", "unknown")
        rows.append(row)

    df = pd.DataFrame(rows)

    # --- Summary Report ---
    st.header("📋 Summary Report")
    st.text_area("LLM-Generated Report", value=summary, height=150, disabled=True)

    # --- Charts ---
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Fused Score by Language Mix")
        if "language_mix" in df.columns and not df["language_mix"].isna().all():
            lang_avg = df.groupby("language_mix")["fused_score"].mean().reset_index()
            st.bar_chart(lang_avg.set_index("language_mix"))
        else:
            st.info("No language_mix data available.")

    with col2:
        st.subheader("Fused Score by Noise Level")
        if "noise_level" in df.columns and not df["noise_level"].isna().all():
            noise_avg = df.groupby("noise_level")["fused_score"].mean().reset_index()
            st.bar_chart(noise_avg.set_index("noise_level"))
        else:
            st.info("No noise_level data available.")

    # --- Clip-Level Drilldown ---
    st.header("🔍 Clip-Level Drilldown")
    st.dataframe(df, use_container_width=True)

        # --- Per-Clip Detail Expander ---
    st.header("📄 Per-Clip Details")
    for i, result in enumerate(results):
        with st.expander(f"Clip {i+1}: {Path(result['audio_path']).name}"):
            st.json(result)
            if result.get("narration_audio_path"):
                st.subheader("🔊 Narration")
                st.audio(result["narration_audio_path"])

else:
    st.info("Click 'Run Analysis' in the sidebar to start processing.")
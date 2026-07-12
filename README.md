# ASR Failure Pattern Analyzer

A Python tool that runs audio clips through multiple speech-to-text (STT) engines, diagnoses WHY errors happen using an LLM, fuses signals into a failure severity score, and visualizes patterns across languages/noise/accents in a Streamlit dashboard.

## Tech Stack

- **Python 3.11**
- **LangGraph** (StateGraph) for the pipeline
- **Groq API** for:
  - `whisper-large-v3-turbo` as one STT engine
  - `llama-3.3-70b-versatile` as the LLM judge for failure diagnosis and report generation
- **faster-whisper** (self-hosted, tiny + base models) as additional STT engines
- **jiwer** for Word Error Rate (WER)
- **Streamlit** for the dashboard
- **pytest** for tests
- **python-dotenv** for API key management

## Project Structure

```
asr-failure-analyzer/
├── data/
│   ├── audio_clips/          # Place .wav/.mp3 audio files here
│   └── ground_truth.csv      # clip_id, filepath, transcript, language_mix, noise_level, accent
├── src/
│   ├── state.py              # PipelineState TypedDict
│   ├── config.py             # env loading, model constants, fusion weights
│   ├── graph.py              # StateGraph definition, wires nodes + edges, batch runner
│   └── nodes/
│       ├── transcribe.py     # Runs all STT engines on one clip
│       ├── wer_score.py      # jiwer WER + word-level diffs per engine
│       ├── diagnose.py       # LLM classifies failure cause per engine
│       ├── fusion.py         # Combines WER + confidence + diagnosis into severity score
│       └── report.py         # LLM writes plain-English summary across all clips
├── dashboard/
│   └── app.py                # Streamlit dashboard
├── tests/
│   └── test_nodes.py         # pytest tests (pure functions + mocked API calls)
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

1. **Clone the repo and navigate to the project directory.**

2. **Install dependencies:**

```bash
pip install -r requirements.txt
```

3. **Set up your Groq API key:**

Copy `.env.example` to `.env` and add your key:

```bash
cp .env.example .env
# Edit .env with your Groq API key
```

Get your API key at [console.groq.com/keys](https://console.groq.com/keys).

4. **Prepare your data:**

Place audio files in `data/audio_clips/` and create `data/ground_truth.csv` with the following columns:
- `clip_id`: Unique identifier
- `filepath`: Path to the audio file (relative to `data/` or absolute)
- `transcript`: Ground-truth transcription
- `language_mix`: e.g., "en", "en-es", "en-zh"
- `noise_level`: e.g., "low", "medium", "high"
- `accent`: e.g., "us", "uk", "indian", "chinese"

## Usage

### Run the Dashboard

```bash
streamlit run dashboard/app.py
```

1. Enter the data directory path in the sidebar.
2. Click "Run Analysis" to process all clips.
3. View the summary report, charts, and clip-level drilldown.

### Run Tests

```bash
pytest tests/ -v
```

## Pipeline Architecture

The LangGraph StateGraph pipeline follows this linear flow with a conditional retry:

```
transcribe_node → wer_node → diagnose_node → fusion_node
                                                  │
                    ┌──────────────────────────────┘
                    ▼ (if contradiction detected)
               diagnose_node (retry, max 1)
                    │
                    ▼
               fusion_node → END
```

The `report_node` runs separately after the batch loop over all clips.

### Fusion Formula

```
fused_score = 0.5 × WER + 0.3 × (1 - confidence) + 0.2 × cause_weight
```

Cause weights:
- background_noise: 0.8
- accent: 0.6
- code_switching: 0.7
- domain_jargon: 0.5
- fast_speech: 0.4
- other: 0.3

### Conditional Retry

If `fused_score ≥ 0.6` but all per-engine WER scores are ≤ 0.05 (a contradiction), the pipeline loops back to `diagnose_node` once to re-diagnose. This handles cases where high severity is flagged despite low WER.
🎙️ ASR Failure Pattern Analyzer


A multi-engine speech-to-text diagnostic pipeline that doesn't just measure how much an ASR model fails — it explains why.



Built with LangGraph, this tool runs audio clips through multiple STT engines, computes Word Error Rate (WER), uses an LLM to diagnose the root cause of each failure (accent, background noise, code-switching, domain jargon, fast speech), and fuses these signals into a single failure severity score. Results are visualized in an interactive Streamlit dashboard that surfaces recurring failure patterns across languages, noise conditions, and accents.


🚩 The Problem

Most ASR evaluation stops at a single number: Word Error Rate. But a 12% WER tells you that something failed — not why. Was it background noise? A Hindi-English code-switch the model wasn't trained on? Domain-specific jargon? Without that diagnosis, teams can't prioritize fixes or understand where their model actually breaks down in production.

This project treats ASR failure analysis the way a debugging tool treats a stack trace — not just "it broke," but "here's exactly what went wrong and why."


⚙️ How It Works

The pipeline is built as a LangGraph StateGraph, with each stage as an independent, testable node:

transcribe_node → wer_node → diagnose_node → fusion_node → report_node

NodeWhat it doestranscribe_nodeRuns each audio clip through multiple STT engines: Groq-hosted whisper-large-v3-turbo and self-hosted faster-whisper (tiny/base)wer_nodeComputes Word Error Rate per engine using jiwer, and extracts word-level diffs (substitutions, deletions, insertions)diagnose_nodeSends the ground truth, wrong transcript, and metadata (language mix, noise level, accent) to an LLM (llama-3.3-70b-versatile via Groq), which classifies the likely failure cause with a confidence scorefusion_nodeCombines WER, transcription confidence, and diagnosed cause into one weighted failure severity score — inspired by evidence-fusion techniques from fraud-detection systems, adapted here for speech signalsreport_nodeGenerates a plain-English summary across all clips: which conditions cause the most failures, which engine performs best, and one actionable recommendation

A conditional retry edge catches contradictions (e.g., high fused severity despite near-zero WER) and re-runs diagnosis once before finalizing.


📊 Dashboard

The Streamlit dashboard (dashboard/app.py) provides:


Bar chart of failure severity grouped by language mix (English vs. Hinglish)
Bar chart of failure severity grouped by noise level (quiet vs. noisy)
Clip-level drilldown table (transcript, ground truth, WER, diagnosed cause)
Auto-generated summary report



🛠️ Tech Stack


LangGraph — StateGraph orchestration with conditional retry logic
Groq API — whisper-large-v3-turbo (STT) and llama-3.3-70b-versatile (failure diagnosis + reporting)
faster-whisper — self-hosted STT engines for cross-engine comparison
jiwer — Word Error Rate and word-level diff computation
Streamlit — interactive dashboard
pytest — unit tests for pure-function nodes (WER scoring, fusion logic)



🚀 Getting Started

1. Clone and set up environment

bashgit clone https://github.com/kathpalsiya01-coder/asr-failure-analyzer.git
cd asr-failure-analyzer
python -m venv venv
venv\Scripts\activate    # Windows
pip install -r requirements.txt

2. Add your API key

bashcopy .env.example .env

Then add your Groq API key to .env:

GROQ_API_KEY=your_key_here

3. Add audio clips and ground truth

Place .wav files in data/audio_clips/ and fill in data/ground_truth.csv with columns:
clip_id, filepath, transcript, language_mix, noise_level, accent

4. Run tests

bashpython -m pytest tests/

5. Launch the dashboard

bashstreamlit run dashboard/app.py


🧪 Testing

Unit tests cover the pure-function nodes (wer_node, fusion_node) directly, with Groq API calls mocked for transcribe_node and diagnose_node so the test suite runs without network calls or cost.


💡 Example Insight


"DeepSeek transcription showed the highest failure severity on Hinglish clips with background noise, primarily due to code-switching — while pure English clips in quiet conditions had near-zero error rates across all engines. Recommendation: prioritize fine-tuning on code-switched, noisy audio before deployment in multilingual customer support settings."



This is the kind of pattern-level insight the tool surfaces automatically — the same insight an ASR/TTS QA engineer would manually dig through logs and transcripts to find.


📌 Why This Project

Most STT demos stop at "here's a transcript." This project goes a layer deeper — treating failure diagnosis itself as a first-class output, using an evidence-fusion approach adapted from fraud/anomaly-detection systems and applied to speech signal quality analysis. It reflects the kind of tooling real ASR/TTS teams need: not just measuring model performance, but understanding where and why it breaks.

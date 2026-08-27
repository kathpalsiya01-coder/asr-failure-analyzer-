"""
Configuration module for the ASR Failure Pattern Analyzer.

Loads environment variables and defines model constants for STT engines and LLM.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# Groq API
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY not found in environment. Set it in your .env file.")

# STT engine constants
GROQ_STT_MODEL: str = "whisper-large-v3-turbo"
FASTER_WHISPER_TINY_MODEL: str = "tiny"
FASTER_WHISPER_BASE_MODEL: str = "base"
GROQ_TTS_MODEL = "canopylabs/orpheus-v1-english"
GROQ_TTS_VOICE = "hannah"  
TTS_OUTPUT_DIR = "data/audio_clips/narrations"

# LLM judge constants
LLM_MODEL: str = "openai/gpt-oss-120b"
LLM_TEMPERATURE: float = 0.2
LLM_MAX_TOKENS: int = 1024

# Fusion weights (used by fusion_node)
WER_WEIGHT: float = 0.5
CONFIDENCE_INVERSE_WEIGHT: float = 0.3
CAUSE_WEIGHT: float = 0.2

# Cause-based severity multipliers for fusion
CAUSE_SEVERITY_MAP: dict[str, float] = {
    "background_noise": 0.8,
    "accent": 0.6,
    "code_switching": 0.7,
    "domain_jargon": 0.5,
    "fast_speech": 0.4,
    "other": 0.3,
}

# Pipeline constants
MAX_RETRIES: int = 1
FUSED_SEVERITY_THRESHOLD: float = 0.6
WER_NEAR_ZERO_THRESHOLD: float = 0.05
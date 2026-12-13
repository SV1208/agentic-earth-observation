"""Configuration for Earth-Agent (local Ollama and online API presets)."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
BENCHMARK_DIR = BASE_DIR / "benchmark"
QUESTIONS_FILE = BENCHMARK_DIR / "questions.json"
LITE_QUESTIONS_FILE = BENCHMARK_DIR / "earth_bench_lite" / "questions.json"
OUTPUT_DIR = BASE_DIR / "outputs"
WORKSPACE_DIR = OUTPUT_DIR / "workspace"

MAX_STEPS = 12
TEMPERATURE = 0.0
REQUEST_TIMEOUT = 120
OLLAMA_NUM_CTX = 16384

# Swap models easily by passing --model <preset_name> or editing DEFAULT_MODEL.
# All presets use the OpenAI-compatible /v1/chat/completions endpoint.
MODEL_PRESETS = {
    # --- Local Ollama models (sized for RTX 4050 6GB VRAM + 16GB RAM) ---
    "ollama_qwen25_7b": {
        "provider": "ollama",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5:7b",
        "api_key": "ollama",
        "supports_vision": False,
    },
    "ollama_qwen3_4b": {
        "provider": "ollama",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen3:4b",
        "api_key": "ollama",
        "supports_vision": False,
    },
    "ollama_qwen35_4b": {
        "provider": "ollama",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen3.5:4b",
        "api_key": "ollama",
        "supports_vision": False,
    },
    "ollama_granite4_3b": {
        "provider": "ollama",
        "base_url": "http://localhost:11434/v1",
        "model": "granite4:3b",
        "api_key": "ollama",
        "supports_vision": False,
    },
    "ollama_llama31_8b": {
        "provider": "ollama",
        "base_url": "http://localhost:11434/v1",
        "model": "llama3.1:8b",
        "api_key": "ollama",
        "supports_vision": False,
    },
    "ollama_qwen25vl_3b": {
        "provider": "ollama",
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5vl:3b",
        "api_key": "ollama",
        "supports_vision": True,
    },
    # --- Online API models ---
    "openai_gpt4o_mini": {
        "provider": "openai",
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "api_key": os.getenv("OPENAI_API_KEY", ""),
        "supports_vision": True,
    },
    "deepseek_chat": {
        "provider": "deepseek",
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
        "api_key": os.getenv("DEEPSEEK_API_KEY", ""),
        "supports_vision": False,
    },
    "gemini_flash": {
        "provider": "gemini",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "model": "gemini-2.5-flash",
        "api_key": os.getenv("GEMINI_API_KEY", ""),
        "supports_vision": True,
    },
}

DEFAULT_MODEL = "ollama_qwen25_7b"
DEFAULT_VISION_MODEL = "ollama_qwen25vl_3b"


def get_model_config(model_name: str) -> dict:
    """Return a model config dict from MODEL_PRESETS, or treat unknown names as an Ollama model."""
    if model_name in MODEL_PRESETS:
        return dict(MODEL_PRESETS[model_name])
    return {
        "provider": "ollama",
        "base_url": "http://localhost:11434/v1",
        "model": model_name,
        "api_key": "ollama",
        "supports_vision": "vl" in model_name.lower() or "vision" in model_name.lower(),
    }

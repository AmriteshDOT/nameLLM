"""Canonical competition schema, label taxonomy, and hardware limits."""
from __future__ import annotations
from pathlib import Path

VALID_MODELS: tuple[str, ...] = (
    # OpenAI (5)
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    # Google (4)
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    # Anthropic (5)
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    # Qwen (1)
    "qwen3.8-max",
    # ZAI (2)
    "glm-5.3",
    "glm-5.3-flash",
    # Moonshot AI (1)
    "kimi-k3",
)

NUM_CLASSES: int = len(VALID_MODELS)  # K = 18
MODEL_TO_IDX: dict[str, int] = {m: i for i, m in enumerate(VALID_MODELS)}
IDX_TO_MODEL: dict[int, str] = {i: m for i, m in enumerate(VALID_MODELS)}

MODEL_TO_PROVIDER: dict[str, str] = {
    "gpt-5.5": "OpenAI",
    "gpt-5.6-luna": "OpenAI",
    "gpt-5.6-sol": "OpenAI",
    "gpt-5.6-terra": "OpenAI",
    "gpt-6-astra": "OpenAI",
    "gemini-3.1-pro-preview": "Google",
    "gemini-3.6-flash": "Google",
    "gemini-3.7-flash": "Google",
    "gemini-3.8-flash": "Google",
    "claude-fable-5": "Anthropic",
    "claude-opus-4-6": "Anthropic",
    "claude-opus-4-8": "Anthropic",
    "claude-opus-5": "Anthropic",
    "claude-sonnet-5": "Anthropic",
    "qwen3.8-max": "Qwen",
    "glm-5.3": "ZAI",
    "glm-5.3-flash": "ZAI",
    "kimi-k3": "Moonshot AI",
}

PROVIDERS: tuple[str, ...] = tuple(sorted(set(MODEL_TO_PROVIDER.values())))
PROVIDER_TO_IDX: dict[str, int] = {p: i for i, p in enumerate(PROVIDERS)}
CLASS_TO_PROVIDER_IDX: tuple[int, ...] = tuple(
    PROVIDER_TO_IDX[MODEL_TO_PROVIDER[m]] for m in VALID_MODELS
)

KAGGLE_DATA_CANDIDATES: tuple[Path, ...] = (
    Path("/kaggle/input/competitions/name-that-llm"),
    Path("/kaggle/input/name-that-llm"),
    Path("./data"),
)

MAX_RUNTIME_SECONDS: int = 9 * 3600
SAFE_INFER_RUNTIME_SECONDS: int = int(7.5 * 3600)
SUBMISSION_FILENAME: str = "submission.parquet"

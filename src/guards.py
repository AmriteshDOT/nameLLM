"""Total-function input sanitization over U and hard submission validation (C_hard <= 0)."""
from __future__ import annotations
import unicodedata
from pathlib import Path
import numpy as np
import pandas as pd

from src.constants import VALID_MODELS, NUM_CLASSES


def sanitize_text_series(series: pd.Series, max_chars: int = 16_000) -> list[str]:
    """Total function over U = X_clean U (U \ X_clean): handles NaN, non-str, NUL bytes,
    empty strings, extreme lengths, and invalid surrogates without altering stylistic punctuation."""
    cleaned: list[str] = []
    for raw in series.tolist():
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            s = ""
        else:
            s = str(raw)
        # Remove NUL and surrogate code points while preserving quotes, dashes, emojis, whitespace
        s = s.replace("\x00", "")
        s = s.encode("utf-8", errors="ignore").decode("utf-8", errors="ignore")
        if len(s) > max_chars:
            # Preserve head + tail stylistic signatures (openings & closings carry high LLM signal)
            half = max_chars // 2
            s = s[:half] + "\n" + s[-half:]
        cleaned.append(s)
    return cleaned


def sanitize_logits(logits: np.ndarray, clip_val: float = 30.0) -> np.ndarray:
    """Guarantees finite (N, K) logits before softmax/calibration."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != NUM_CLASSES:
        raise ValueError(f"Expected logits shape (N, {NUM_CLASSES}), got {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=clip_val, neginf=-clip_val)
    return np.clip(arr, -clip_val, clip_val)


def validate_and_write_submission(
    test_ids: pd.Series | list[str],
    pred_labels: list[str] | np.ndarray,
    output_path: Path | str = "submission.parquet",
) -> pd.DataFrame:
    """Enforces every hard competition constraint C_hard <= 0 before disk commit."""
    ids = pd.Series(test_ids, dtype="string")
    preds = pd.Series(pred_labels, dtype="string")

    if len(ids) != len(preds):
        raise ValueError(f"Row count mismatch: test_ids={len(ids)} vs preds={len(preds)}")
    if ids.isna().any() or preds.isna().any():
        raise ValueError("Null values detected in submission id or model column.")
    if ids.duplicated().any():
        raise ValueError("Duplicate id values detected in submission.")

    valid_set = set(VALID_MODELS)
    invalid = set(preds.unique()) - valid_set
    if invalid:
        raise ValueError(f"Invalid predicted model labels outside VALID_MODELS: {invalid}")

    sub = pd.DataFrame({"id": ids.astype(str), "model": preds.astype(str)})
    out_path = Path(output_path)
    sub.to_parquet(out_path, index=False)

    # Read-back verification (catches parquet schema/serialization corruption)
    check = pd.read_parquet(out_path)
    assert list(check.columns) == ["id", "model"], f"Bad columns: {list(check.columns)}"
    assert len(check) == len(ids), f"Read-back row mismatch: {len(check)} != {len(ids)}"
    assert check["id"].equals(sub["id"]), "ID ordering mismatch after parquet write."
    assert set(check["model"].unique()).issubset(valid_set), "Invalid labels after parquet write."
    return check

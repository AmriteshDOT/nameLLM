"""Offline Internet-OFF Kaggle Inference Entrypoint -> submission.parquet.
Enforces runtime guardrails, total-function sanitization, Bayes-optimal logit adjustment,
and optional validated transductive prompt clustering."""
from __future__ import annotations
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.constants import (
    KAGGLE_DATA_CANDIDATES,
    IDX_TO_MODEL,
    SUBMISSION_FILENAME,
    SAFE_INFER_RUNTIME_SECONDS,
)
from src.guards import sanitize_text_series, validate_and_write_submission
from src.postprocess.transductive import capacitated_prompt_assignment, TransductiveConfig


def resolve_data_dir(explicit_dir: Path | None = None) -> Path:
    if explicit_dir is not None and (explicit_dir / "test.csv").exists():
        return explicit_dir
    for cand in KAGGLE_DATA_CANDIDATES:
        if (cand / "test.csv").exists():
            return cand
    raise FileNotFoundError("Could not locate test.csv in Kaggle input paths.")


def run_inference(
    artifact_dir: Path | str,
    data_dir: Path | None = None,
    output_path: Path | str = SUBMISSION_FILENAME,
    external_test_logits: list[np.ndarray] | None = None,
    test_embeddings: np.ndarray | None = None,
    transductive_cfg: TransductiveConfig | None = None,
) -> pd.DataFrame:
    t0 = time.monotonic()
    d_dir = resolve_data_dir(data_dir)
    test_df = pd.read_csv(d_dir / "test.csv")
    texts = sanitize_text_series(test_df["text"])

    bundle = joblib.load(Path(artifact_dir) / "cpu_artifacts.joblib")
    fold_models = bundle["fold_linear"]
    cal = bundle["calibrator"]

    lin_logits = np.mean([m.predict_logits(texts) for m in fold_models], axis=0)

    if external_test_logits is not None:
        all_logits = [lin_logits] + external_test_logits
        combined = cal.combine_logits(all_logits)
    else:
        # Single-modality calibrated balanced-accuracy decision rule
        combined = lin_logits / cal.temperatures[0]

    # Time-budget check before optional transductive assignment
    elapsed = time.monotonic() - t0
    if test_embeddings is not None and elapsed < SAFE_INFER_RUNTIME_SECONDS:
        pred_idx = capacitated_prompt_assignment(combined, test_embeddings, transductive_cfg)
    else:
        pred_idx = np.argmax(combined, axis=1)

    pred_labels = [IDX_TO_MODEL[int(i)] for i in pred_idx]
    return validate_and_write_submission(test_df["id"], pred_labels, output_path=output_path)


if __name__ == "__main__":
    run_inference(artifact_dir=Path("/kaggle/input/name-that-llm-artifacts"))

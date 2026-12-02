"""Unified Leak-Free OOF Training Pipeline (f_0 + GBDT Stylometrics + Calibration + Stress Audit)."""
from __future__ import annotations
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from src.constants import MODEL_TO_IDX, IDX_TO_MODEL, NUM_CLASSES
from src.guards import sanitize_text_series
from src.validation import (
    make_prompt_folds,
    compute_balanced_accuracy,
    simulate_imbalanced_prior_stress,
)
from src.features.tfidf_pipeline import LexicalStylometricLinearModel, TfidfLinearConfig
from src.features.stylometrics import build_stylometric_dataframe
from src.models.gbdt_trainer import train_predict_lgbm_fold, GBDTConfig
from src.postprocess.calibration import EnsembleCalibrator


def run_cpu_baseline_stack(
    train_df: pd.DataFrame,
    artifact_dir: Path | str,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    texts = sanitize_text_series(train_df["text"])
    y = train_df["model"].map(MODEL_TO_IDX).to_numpy()
    folds = make_prompt_folds(train_df, n_splits=n_splits, seed=seed)

    oof_linear = np.zeros((len(train_df), NUM_CLASSES), dtype=np.float64)
    oof_gbdt = np.zeros((len(train_df), NUM_CLASSES), dtype=np.float64)

    S_all = build_stylometric_dataframe(texts)
    linear_models = []

    for f in range(n_splits):
        tr_idx = np.where(folds != f)[0]
        va_idx = np.where(folds == f)[0]

        lin = LexicalStylometricLinearModel(TfidfLinearConfig())
        lin.fit([texts[i] for i in tr_idx], y[tr_idx])
        oof_linear[va_idx] = lin.predict_logits([texts[i] for i in va_idx])
        linear_models.append(lin)

        va_gbdt, _ = train_predict_lgbm_fold(
            S_all.iloc[tr_idx], y[tr_idx], S_all.iloc[va_idx], y[va_idx],
            cfg=GBDTConfig(n_estimators=400, seed=seed + f),
        )
        oof_gbdt[va_idx] = va_gbdt

    cal = EnsembleCalibrator.fit_oof([oof_linear, oof_gbdt], y, tau=1.0)
    ens_logits = cal.combine_logits([oof_linear, oof_gbdt])
    ens_preds = np.argmax(ens_logits, axis=1)

    metrics = {
        "oof_linear_bal_acc": compute_balanced_accuracy(y, np.argmax(oof_linear, axis=1)),
        "oof_gbdt_bal_acc": compute_balanced_accuracy(y, np.argmax(oof_gbdt, axis=1)),
        "oof_ensemble_bal_acc": compute_balanced_accuracy(y, ens_preds),
        "weights": cal.weights.tolist(),
        "temperatures": cal.temperatures,
    }
    stress = simulate_imbalanced_prior_stress(
        y, ens_logits, predict_fn=lambda l: np.argmax(l, axis=1), n_trials=30, seed=seed
    )
    metrics["imbalanced_stress_mean"] = stress["mean_bal_acc"]
    metrics["imbalanced_stress_worst5pct"] = stress["worst_5pct_bal_acc"]

    # Fit full-data linear model for fast inference fallback + save calibrator
    full_lin = LexicalStylometricLinearModel(TfidfLinearConfig()).fit(texts, y)
    joblib.dump({"fold_linear": linear_models, "full_linear": full_lin, "calibrator": cal}, artifact_dir / "cpu_artifacts.joblib")
    (artifact_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics

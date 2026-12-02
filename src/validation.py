"""Leak-free prompt-grouped CV and imbalanced test-prior stress evaluation."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, GroupKFold

from src.constants import MODEL_TO_IDX, NUM_CLASSES


def make_prompt_folds(
    df: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Assigns folds strictly grouped by prompt_id so Q_val intersect Q_train = empty.
    Uses StratifiedGroupKFold to preserve uniform class distribution across folds."""
    y = df["model"].map(MODEL_TO_IDX).to_numpy()
    groups = df["prompt_id"].astype(str).to_numpy()

    folds = np.full(len(df), -1, dtype=np.int32)
    try:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        splits = list(splitter.split(df, y, groups))
    except Exception:
        splitter = GroupKFold(n_splits=n_splits)
        splits = list(splitter.split(df, y, groups))

    for fold_idx, (_, val_idx) in enumerate(splits):
        folds[val_idx] = fold_idx

    # Hard leak verification: zero prompt overlap across folds
    for f in range(n_splits):
        tr_prompts = set(groups[folds != f])
        va_prompts = set(groups[folds == f])
        assert tr_prompts.isdisjoint(va_prompts), f"Prompt leakage detected in fold {f}!"
    return folds


def compute_balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(balanced_accuracy_score(y_true, y_pred))


def per_class_recall(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    recalls = np.zeros(NUM_CLASSES, dtype=np.float64)
    for k in range(NUM_CLASSES):
        mask = y_true == k
        recalls[k] = float(np.mean(y_pred[mask] == k)) if mask.any() else np.nan
    return recalls


def simulate_imbalanced_prior_stress(
    y_true: np.ndarray,
    logits: np.ndarray,
    predict_fn,
    n_trials: int = 50,
    dirichlet_alpha: float = 0.5,
    seed: int = 42,
) -> dict[str, float]:
    """Tests invariance/robustness of a decision rule under skewed unknown pi_test(y) ~ Dir(alpha).
    Mirrors the competition shift where pi_pub != pi_priv != Uniform(1/18)."""
    rng = np.random.default_rng(seed)
    scores = []
    idx_by_class = [np.where(y_true == k)[0] for k in range(NUM_CLASSES)]

    for _ in range(n_trials):
        pi_test = rng.dirichlet(np.full(NUM_CLASSES, dirichlet_alpha))
        # Ensure every class has at least 5 samples to match competition non-zero support
        counts = np.maximum(5, np.round(pi_test * len(y_true)).astype(int))
        sampled_idx = np.concatenate([
            rng.choice(idx_by_class[k], size=counts[k], replace=True)
            for k in range(NUM_CLASSES) if len(idx_by_class[k]) > 0
        ])
        y_sub = y_true[sampled_idx]
        l_sub = logits[sampled_idx]
        y_hat = predict_fn(l_sub)
        scores.append(compute_balanced_accuracy(y_sub, y_hat))

    arr = np.asarray(scores, dtype=np.float64)
    return {
        "mean_bal_acc": float(arr.mean()),
        "std_bal_acc": float(arr.std()),
        "worst_5pct_bal_acc": float(np.quantile(arr, 0.05)),
    }

"""Tabular GBDT (LightGBM / CatBoost) trainer over stylometric + proxy-surprisal features."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

from src.constants import NUM_CLASSES


@dataclass
class GBDTConfig:
    n_estimators: int = 1200
    learning_rate: float = 0.03
    num_leaves: int = 31
    subsample: float = 0.8
    colsample_bytree: float = 0.6
    reg_alpha: float = 1.0
    reg_lambda: float = 5.0
    early_stopping_rounds: int = 80
    seed: int = 42


def train_predict_lgbm_fold(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_te: pd.DataFrame | None = None,
    cfg: GBDTConfig | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Fits LightGBM multiclass classifier and returns raw log-odds (logits) for val and test."""
    cfg = cfg or GBDTConfig()
    try:
        import lightgbm as lgb

        model = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=NUM_CLASSES,
            n_estimators=cfg.n_estimators,
            learning_rate=cfg.learning_rate,
            num_leaves=cfg.num_leaves,
            subsample=cfg.subsample,
            subsample_freq=1,
            colsample_bytree=cfg.colsample_bytree,
            reg_alpha=cfg.reg_alpha,
            reg_lambda=cfg.reg_lambda,
            class_weight="balanced",
            random_state=cfg.seed,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(
            X_tr,
            y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(cfg.early_stopping_rounds, verbose=False)],
        )
        va_logits = np.asarray(model.predict(X_va, raw_score=True), dtype=np.float64)
        te_logits = (
            np.asarray(model.predict(X_te, raw_score=True), dtype=np.float64)
            if X_te is not None else None
        )
        return va_logits, te_logits
    except ImportError:
        # Deterministic fallback to HistGradientBoostingClassifier if LightGBM is absent
        from sklearn.ensemble import HistGradientBoostingClassifier

        model = HistGradientBoostingClassifier(
            max_iter=min(cfg.n_estimators, 300),
            learning_rate=cfg.learning_rate,
            max_leaf_nodes=cfg.num_leaves,
            l2_regularization=cfg.reg_lambda,
            class_weight="balanced",
            random_state=cfg.seed,
        )
        model.fit(X_tr, y_tr)
        va_logits = np.asarray(model.decision_function(X_va), dtype=np.float64)
        te_logits = (
            np.asarray(model.decision_function(X_te), dtype=np.float64)
            if X_te is not None else None
        )
        return va_logits, te_logits

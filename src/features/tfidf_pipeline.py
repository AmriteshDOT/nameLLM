"""f_0: Minimal Feasible Solver — Multi-granular Lexical/Char/Punct TF-IDF + Regularized Linear Logits."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

from src.constants import NUM_CLASSES
from src.features.stylometrics import build_stylometric_dataframe


@dataclass
class TfidfLinearConfig:
    word_max_features: int = 35_000
    char_max_features: int = 60_000
    char_wb_max_features: int = 30_000
    C: float = 2.5
    max_iter: int = 1000
    use_stylometrics: bool = True


class LexicalStylometricLinearModel:
    """Prompt-leak-free fast baseline producing well-calibrated 18-class logits."""

    def __init__(self, cfg: TfidfLinearConfig | None = None):
        self.cfg = cfg or TfidfLinearConfig()
        self.vectorizer = FeatureUnion([
            ("word_ngrams", TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 3),
                min_df=2,
                max_features=self.cfg.word_max_features,
                sublinear_tf=True,
                lowercase=False,
                token_pattern=r"(?u)\b\w+\b|[.,;:!?—–\-()'\"“”‘’]",
            )),
            ("char_ngrams", TfidfVectorizer(
                analyzer="char",
                ngram_range=(2, 6),
                min_df=3,
                max_features=self.cfg.char_max_features,
                sublinear_tf=True,
            )),
            ("char_wb_ngrams", TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                min_df=3,
                max_features=self.cfg.char_wb_max_features,
                sublinear_tf=True,
            )),
        ])
        self.scaler = StandardScaler()
        self.clf = LogisticRegression(
            C=self.cfg.C,
            max_iter=self.cfg.max_iter,
            class_weight="balanced",
            solver="lbfgs",
        )

    def _transform_features(self, texts: list[str], fit: bool) -> sparse.csr_matrix:
        X_tfidf = self.vectorizer.fit_transform(texts) if fit else self.vectorizer.transform(texts)
        if not self.cfg.use_stylometrics:
            return X_tfidf
        S_df = build_stylometric_dataframe(texts)
        S = self.scaler.fit_transform(S_df.to_numpy()) if fit else self.scaler.transform(S_df.to_numpy())
        S = S / np.sqrt(S.shape[1])
        return sparse.hstack([X_tfidf, sparse.csr_matrix(S)], format="csr")

    def fit(self, texts: list[str], y: np.ndarray) -> "LexicalStylometricLinearModel":
        X = self._transform_features(texts, fit=True)
        self.clf.fit(X, y)
        return self

    def predict_logits(self, texts: list[str]) -> np.ndarray:
        X = self._transform_features(texts, fit=False)
        logits = self.clf.decision_function(X)
        if logits.shape[1] == NUM_CLASSES:
            return logits.astype(np.float64)
        out = np.full((len(texts), NUM_CLASSES), -20.0, dtype=np.float64)
        for j, cls_idx in enumerate(self.clf.classes_):
            out[:, int(cls_idx)] = logits[:, j]
        return out

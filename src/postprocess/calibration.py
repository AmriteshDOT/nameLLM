"""f_3: Temperature Scaling (Guo et al., 2017), Convex Logit Ensembling, and
Bayes-Optimal Balanced-Accuracy Decision Rule (Menon et al., ICML 2013 & ICLR 2021)."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax

from src.constants import NUM_CLASSES
from src.guards import sanitize_logits


def fit_temperature(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fits scalar temperature T > 0 minimizing NLL on OOF predictions."""
    z = sanitize_logits(logits)

    def nll(log_t: np.ndarray) -> float:
        t = float(np.exp(log_t[0]))
        lp = log_softmax(z / t, axis=1)
        return float(-np.mean(lp[np.arange(len(y_true)), y_true]))

    res = minimize(nll, x0=np.array([0.0]), method="BFGS")
    return float(np.clip(np.exp(res.x[0]), 0.1, 10.0))


def logit_adjust_balanced_accuracy(
    logits: np.ndarray,
    train_priors: np.ndarray,
    tau: float = 1.0,
) -> np.ndarray:
    """Menon et al. (ICLR 2021) Theorem 1:
    h*(x) = argmax_k [ log P_train(y=k | x) - tau * log pi_train(k) ]
          = argmax_k log p(x | y=k)  (when tau=1 and logits are calibrated).
    Strictly INVARIANT to arbitrary unknown pi_test(y) under label shift."""
    z = sanitize_logits(logits)
    log_p = log_softmax(z, axis=1)
    pi = np.clip(np.asarray(train_priors, dtype=np.float64), 1e-8, 1.0)
    pi = pi / pi.sum()
    return log_p - tau * np.log(pi)[None, :]


@dataclass
class EnsembleCalibrator:
    temperatures: list[float]
    weights: np.ndarray
    train_priors: np.ndarray
    tau: float = 1.0

    @classmethod
    def fit_oof(
        cls,
        oof_logits_list: list[np.ndarray],
        y_true: np.ndarray,
        tau: float = 1.0,
        l2_reg: float = 1e-2,
    ) -> "EnsembleCalibrator":
        """1. Calibrates each base model with scalar temperature T_m.
        2. Optimizes simplex weights w >= 0, sum(w)=1 minimizing balanced NLL + L2 shrinkage."""
        M = len(oof_logits_list)
        temps = [fit_temperature(z, y_true) for z in oof_logits_list]
        cal_logp = [log_softmax(sanitize_logits(z) / t, axis=1) for z, t in zip(oof_logits_list, temps)]

        counts = np.bincount(y_true, minlength=NUM_CLASSES).astype(np.float64)
        train_priors = np.maximum(counts, 1.0) / np.maximum(counts.sum(), 1.0)
        sample_weights = 1.0 / (NUM_CLASSES * train_priors[y_true])
        sample_weights = sample_weights / sample_weights.sum()

        def obj(u: np.ndarray) -> float:
            w = softmax(u)
            blend = sum(w[m] * cal_logp[m] for m in range(M))
            lp = log_softmax(blend, axis=1)
            nll = -np.sum(sample_weights * lp[np.arange(len(y_true)), y_true])
            reg = l2_reg * np.sum((w - 1.0 / M) ** 2)
            return float(nll + reg)

        res = minimize(obj, x0=np.zeros(M), method="BFGS")
        weights = softmax(res.x)
        return cls(temperatures=temps, weights=weights, train_priors=train_priors, tau=tau)

    def combine_logits(self, logits_list: list[np.ndarray]) -> np.ndarray:
        assert len(logits_list) == len(self.weights)
        blend = np.zeros((len(logits_list[0]), NUM_CLASSES), dtype=np.float64)
        for m, z in enumerate(logits_list):
            blend += self.weights[m] * log_softmax(sanitize_logits(z) / self.temperatures[m], axis=1)
        return logit_adjust_balanced_accuracy(blend, self.train_priors, tau=self.tau)

    def predict(self, logits_list: list[np.ndarray]) -> np.ndarray:
        return np.argmax(self.combine_logits(logits_list), axis=1)

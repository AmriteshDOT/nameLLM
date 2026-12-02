"""f_4: Uncertainty-Gated Transductive Prompt-Cluster Deconfounding & Capacitated Assignment.
Exploits the natural block-design structure (each prompt answered <= 1 time per model) ONLY inside
high-confidence semantic clusters (size 2..18, pairwise cosine >= tau_sim), using exact rectangular
Linear Sum Assignment (Jonker-Volgenant / Kuhn-Munkres) with an adaptive slack/abstain safeguard."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse.csgraph import connected_components

from src.constants import NUM_CLASSES
from src.guards import sanitize_logits


@dataclass
class TransductiveConfig:
    cosine_threshold: float = 0.78      # Calibrated on train.csv true prompt_id clusters
    min_cluster_size: int = 2
    max_cluster_size: int = NUM_CLASSES
    exclusivity_weight: float = 0.5     # Convex blend [0, 1] between independent & mutually-exclusive
    slack_margin: float = 1.5           # Allows duplicate model assignment if posterior margin >> slack


def cluster_latent_prompts(embeddings: np.ndarray, cosine_threshold: float) -> list[np.ndarray]:
    """L2-normalizes semantic passage embeddings and extracts tight connected components."""
    X = np.asarray(embeddings, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = X / np.maximum(norms, 1e-12)
    sim = X @ X.T
    adj = (sim >= cosine_threshold).astype(np.int32)
    np.fill_diagonal(adj, 0)
    n_comp, labels = connected_components(adj, directed=False)
    clusters = [np.where(labels == c)[0] for c in range(n_comp)]
    return clusters


def capacitated_prompt_assignment(
    log_likelihoods: np.ndarray,
    embeddings: np.ndarray | None,
    cfg: TransductiveConfig | None = None,
) -> np.ndarray:
    """Solves max_{Z in {0,1}^{m x K}} sum_{i,k} Z_{ik} L_{ik}
       s.t. sum_k Z_{ik} = 1 (each passage gets 1 label)
            sum_i Z_{ik} <= 1 (each model appears AT MOST ONCE per high-confidence prompt cluster).
    Safely falls back to independent argmax on singletons or over-merged clusters (>18)."""
    cfg = cfg or TransductiveConfig()
    L = sanitize_logits(log_likelihoods)
    preds = np.argmax(L, axis=1)

    if embeddings is None or cfg.exclusivity_weight <= 0.0:
        return preds

    clusters = cluster_latent_prompts(embeddings, cfg.cosine_threshold)
    for idx in clusters:
        m = len(idx)
        if m < cfg.min_cluster_size or m > cfg.max_cluster_size:
            continue

        # Submatrix L_c of shape (m, K=18)
        L_c = L[idx]
        # Rectangular exact maximum weight matching: maximize sum L_c[i, k] -> minimize -L_c
        row_ind, col_ind = linear_sum_assignment(-L_c)

        # Safeguard against misspecified cluster merge (non-exclusive true models):
        # Accept assignment for item i only if its cost penalty vs independent argmax <= slack_margin
        indep_best = np.max(L_c, axis=1)
        indep_arg = np.argmax(L_c, axis=1)
        for r, c in zip(row_ind, col_ind):
            gain_loss = indep_best[r] - L_c[r, c]
            if gain_loss <= cfg.slack_margin * cfg.exclusivity_weight:
                preds[idx[r]] = c
            else:
                preds[idx[r]] = indep_arg[r]
    return preds

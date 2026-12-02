"""f_2b: White-Box Proxy Surprisal, Conditional Curvature, and Transition Fingerprints.
Implements single-forward-pass Observer-Performer statistics grounded in:
- Binoculars (Hans et al., ICML 2024): Cross-perplexity ratio log PPL_obs / X-PPL(obs, perf)
- Fast-DetectGPT (Bao et al., ICLR 2024): Analytical conditional probability curvature
- DetectLLM-LRR (Su et al., EMNLP 2023): Log-Likelihood / Log-Rank ratio
- TRACE (EMNLP 2026): Token-rank & entropy transition trajectory summaries."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class ProxyPairConfig:
    name: str
    observer_path: str     # Local Kaggle Dataset/Model path (Internet OFF)
    performer_path: str    # Instruct/aligned sibling or same model if single-proxy
    max_length: int = 512
    batch_size: int = 8


def compute_token_trajectory_stats(
    log_probs: np.ndarray,
    entropies: np.ndarray,
    ranks: np.ndarray,
    mean_log_probs: np.ndarray,
    var_log_probs: np.ndarray,
    cross_entropies: np.ndarray | None = None,
    prefix: str = "proxy",
) -> dict[str, float]:
    """Pure numerical operator mapping 1D token trajectories (length T) to fixed-dim fingerprint."""
    T = max(len(log_probs), 1)
    nll = -log_probs
    log_ranks = np.log1p(np.maximum(ranks, 0.0))

    # Fast-DetectGPT conditional curvature: (sum(log p) - sum(mu)) / sqrt(sum(var))
    denom = float(np.sqrt(np.maximum(np.sum(var_log_probs), 1e-8)))
    curvature = float((np.sum(log_probs) - np.sum(mean_log_probs)) / denom)

    # DetectLLM-LRR: |mean(log_p)| / mean(log_rank)
    lrr = float(np.mean(nll) / max(float(np.mean(log_ranks)), 1e-6))

    # First-order Markov transition differences (TRACE-inspired trajectory dynamics)
    dnll = np.diff(nll) if T > 1 else np.array([0.0])
    dent = np.diff(entropies) if T > 1 else np.array([0.0])

    # Split passage into opening (first 25%) vs closing (last 25%) to capture framing/ending bias
    q = max(1, T // 4)
    feats = {
        f"{prefix}_nll_mean": float(np.mean(nll)),
        f"{prefix}_nll_std": float(np.std(nll)),
        f"{prefix}_nll_q10": float(np.quantile(nll, 0.10)),
        f"{prefix}_nll_q50": float(np.quantile(nll, 0.50)),
        f"{prefix}_nll_q90": float(np.quantile(nll, 0.90)),
        f"{prefix}_nll_head_tail_diff": float(np.mean(nll[:q]) - np.mean(nll[-q:])),
        f"{prefix}_ent_mean": float(np.mean(entropies)),
        f"{prefix}_ent_std": float(np.std(entropies)),
        f"{prefix}_ent_q90": float(np.quantile(entropies, 0.90)),
        f"{prefix}_logrank_mean": float(np.mean(log_ranks)),
        f"{prefix}_logrank_std": float(np.std(log_ranks)),
        f"{prefix}_top1_frac": float(np.mean(ranks == 0)),
        f"{prefix}_top10_frac": float(np.mean(ranks < 10)),
        f"{prefix}_tail_frac": float(np.mean(ranks >= 100)),
        f"{prefix}_fast_detect_curv": curvature,
        f"{prefix}_lrr": lrr,
        f"{prefix}_dnll_abs_mean": float(np.mean(np.abs(dnll))),
        f"{prefix}_dnll_std": float(np.std(dnll)),
        f"{prefix}_dent_abs_mean": float(np.mean(np.abs(dent))),
    }
    if cross_entropies is not None and len(cross_entropies) == T:
        # Binoculars ratio: PPL_observer / X-PPL(observer, performer) in log-domain -> mean(nll) / mean(xppl)
        xppl = float(np.mean(cross_entropies))
        feats[f"{prefix}_xppl_mean"] = xppl
        feats[f"{prefix}_binoculars_ratio"] = float(np.mean(nll) / max(xppl, 1e-6))
        feats[f"{prefix}_nll_minus_xppl"] = float(np.mean(nll) - xppl)
    return feats


def extract_proxy_features_torch(
    texts: list[str],
    cfg: ProxyPairConfig,
    device: str = "cuda:0",
) -> pd.DataFrame:
    """Runs frozen FP16 CausalLM forward passes (no gradients, T4-friendly) to extract
    exact token log-probs, entropy, rank, Fast-DetectGPT curvature, and Binoculars X-PPL."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.observer_path, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    obs_model = AutoModelForCausalLM.from_pretrained(
        cfg.observer_path,
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to(device).eval()

    same_model = cfg.observer_path == cfg.performer_path
    perf_model = obs_model if same_model else AutoModelForCausalLM.from_pretrained(
        cfg.performer_path,
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to(device).eval()

    rows: list[dict[str, float]] = []
    with torch.inference_mode():
        for start in range(0, len(texts), cfg.batch_size):
            batch = texts[start : start + cfg.batch_size]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=cfg.max_length,
            ).to(device)

            obs_logits = obs_model(**enc).logits[:, :-1, :].float()
            perf_logits = obs_logits if same_model else perf_model(**enc).logits[:, :-1, :].float()

            target_ids = enc["input_ids"][:, 1:]
            mask = enc["attention_mask"][:, 1:].bool()

            log_p_obs = torch.log_softmax(obs_logits, dim=-1)
            p_obs = log_p_obs.exp()
            log_p_perf = log_p_obs if same_model else torch.log_softmax(perf_logits, dim=-1)

            tok_logp = log_p_obs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
            ent = -(p_obs * log_p_obs).sum(dim=-1)
            # Analytical mean & variance of log p(w | context) for Fast-DetectGPT curvature
            mu = -ent
            second_moment = (p_obs * (log_p_obs ** 2)).sum(dim=-1)
            var = torch.clamp(second_moment - mu ** 2, min=1e-8)

            # Exact token rank: count of vocab tokens with strictly higher log-prob
            ranks = (log_p_obs > tok_logp.unsqueeze(-1)).sum(dim=-1).float()
            # Binoculars cross-entropy H(p_perf || p_obs) = -sum p_perf * log p_obs
            xppl_tok = -(log_p_perf.exp() * log_p_obs).sum(dim=-1)

            for i in range(len(batch)):
                m = mask[i]
                if m.sum().item() == 0:
                    rows.append(compute_token_trajectory_stats(
                        np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1), np.ones(1),
                        np.ones(1), prefix=cfg.name,
                    ))
                else:
                    rows.append(compute_token_trajectory_stats(
                        tok_logp[i, m].cpu().numpy(),
                        ent[i, m].cpu().numpy(),
                        ranks[i, m].cpu().numpy(),
                        mu[i, m].cpu().numpy(),
                        var[i, m].cpu().numpy(),
                        xppl_tok[i, m].cpu().numpy(),
                        prefix=cfg.name,
                    ))

    del obs_model
    if not same_model:
        del perf_model
    torch.cuda.empty_cache()
    return pd.DataFrame(rows, dtype=np.float32)

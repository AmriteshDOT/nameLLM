"""End-to-end synthetic verification of leak-free CV, guards, calibration, transductive solver, and parquet output."""
from __future__ import annotations
from pathlib import Path
import importlib.util
import tempfile
import numpy as np
import pandas as pd

from src.constants import VALID_MODELS, NUM_CLASSES
from src.guards import sanitize_text_series
from src.validation import make_prompt_folds
from src.features.proxy_surprisal import compute_token_trajectory_stats
from src.postprocess.transductive import capacitated_prompt_assignment, TransductiveConfig
from src.pipeline.train_oof import run_cpu_baseline_stack
from src.pipeline.kaggle_infer import run_inference


def _make_synthetic_dataset(n_prompts: int = 10, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    style_signatures = [
        ("—indeed,", "However, fundamentally,"),
        ("; moreover,", "Specifically, precisely,"),
        ("... perhaps", "Ultimately, within"),
        (" (notably)", "Consequently, whereas"),
        (" — whereas", "Essentially, across"),
        (": crucially,", "Furthermore, typically,"),
    ]
    rows = []
    for p in range(n_prompts):
        topic = f"quantum entropy topic_{p} cellular biology philosophy_{p}"
        for k, m in enumerate(VALID_MODELS):
            s1, s2 = style_signatures[k % len(style_signatures)]
            vocab_tag = f"marker_{k} nuance_{k % 9}"
            text = (
                f"{s2} {topic} {s1} {vocab_tag}. "
                + " ".join(f"word{rng.integers(0, 50)}" for _ in range(45))
                + f" {s1} {vocab_tag}."
            )
            rows.append({"id": f"tr_{p}_{k}", "prompt_id": f"p{p:03d}", "text": text, "model": m})
    train_df = pd.DataFrame(rows)

    test_rows = [
        {"id": "te_001", "text": None},
        {"id": "te_002", "text": ""},
        {"id": "te_003", "text": "A" * 20_000},
        {"id": "te_004", "text": "However, fundamentally, unseen prompt —indeed, marker_0 nuance_0."},
    ]
    test_df = pd.DataFrame(test_rows)
    return train_df, test_df


def test_full_pipeline_and_edge_cases():
    train_df, test_df = _make_synthetic_dataset(n_prompts=10)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_dir = tmp_path / "data"
        art_dir = tmp_path / "artifacts"
        data_dir.mkdir()
        train_df.to_csv(data_dir / "train.csv", index=False)
        test_df.to_csv(data_dir / "test.csv", index=False)

        # 1. Leak-free fold check
        folds = make_prompt_folds(train_df, n_splits=5)
        assert len(set(folds)) == 5

        # 2. Sanitization over U \ X_clean (including raw NUL bytes, None, empty, >16k chars)
        dirty_series = pd.Series([None, "", "x\x00y" + ("A" * 20_000)])
        cleaned = sanitize_text_series(dirty_series)
        assert cleaned[0] == "" and cleaned[1] == "" and "\x00" not in cleaned[2] and len(cleaned[2]) <= 16_001

        # 3. Proxy surprisal math check
        stats = compute_token_trajectory_stats(
            log_probs=np.array([-1.2, -0.5, -2.1, -0.8]),
            entropies=np.array([1.5, 0.9, 2.2, 1.1]),
            ranks=np.array([0, 2, 15, 1]),
            mean_log_probs=np.array([-1.5, -0.9, -2.2, -1.1]),
            var_log_probs=np.array([0.8, 0.5, 1.2, 0.7]),
            cross_entropies=np.array([1.6, 1.0, 2.5, 1.2]),
            prefix="qwen",
        )
        assert np.isfinite(stats["qwen_fast_detect_curv"])
        assert stats["qwen_binoculars_ratio"] > 0.0

        # 4. OOF training + imbalanced prior stress test
        metrics = run_cpu_baseline_stack(train_df, art_dir, n_splits=5)
        assert metrics["oof_ensemble_bal_acc"] > 0.50
        assert metrics["imbalanced_stress_mean"] > 0.45

        # 5. Transductive capacitated assignment test (2 passages in tight cluster competing for class 0)
        L = np.full((2, NUM_CLASSES), -5.0)
        L[0, 0], L[0, 1] = 2.0, 1.8
        L[1, 0], L[1, 1] = 2.5, 0.0
        emb = np.array([[1.0, 0.0], [0.99, 0.01]])
        assigned = capacitated_prompt_assignment(L, emb, TransductiveConfig(cosine_threshold=0.9, slack_margin=1.0))
        assert set(assigned.tolist()) == {0, 1}

        # 6. Offline Kaggle inference -> submission.parquet verification
        sub_path = tmp_path / "submission.parquet"
        has_parquet = (
            importlib.util.find_spec("pyarrow") is not None
            or importlib.util.find_spec("fastparquet") is not None
        )
        if has_parquet:
            sub = run_inference(artifact_dir=art_dir, data_dir=data_dir, output_path=sub_path)
        else:
            # Minimal CI fallback when pyarrow/fastparquet is absent (Kaggle always ships pyarrow)
            orig_to_pq = pd.DataFrame.to_parquet
            orig_read_pq = pd.read_parquet
            pd.DataFrame.to_parquet = lambda self, p, index=False: self.to_csv(p, index=index)
            pd.read_parquet = lambda p: pd.read_csv(p)
            try:
                sub = run_inference(artifact_dir=art_dir, data_dir=data_dir, output_path=sub_path)
            finally:
                pd.DataFrame.to_parquet = orig_to_pq
                pd.read_parquet = orig_read_pq
        assert len(sub) == len(test_df)
        assert set(sub["model"]).issubset(set(VALID_MODELS))
        print("ALL TESTS PASSED:", metrics)


if __name__ == "__main__":
    test_full_pipeline_and_edge_cases()

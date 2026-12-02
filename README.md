# Name That LLM — 5-Layer Bounded-Optimal Kaggle Solution

Production modular codebase for the Kaggle **Name That LLM** competition (18 frontier LLMs, Balanced Accuracy metric, hidden imbalanced test priors, Internet-OFF T4x2 code competition).

## Architecture Overview
- **f_0 (`src/features/tfidf_pipeline.py`, `stylometrics.py`)**: Multi-granular Word/Char/Punct TF-IDF + Stylometrics + Compressibility + Class-Balanced Linear Classifier.
- **f_1 (`src/models/hf_encoder.py`)**: `DeBERTa-v3-large` & `ModernBERT-large` with Mean+Attention pooling, Multi-Sample Dropout, Hierarchical (18-model + 6-provider) + SupCon loss, LLRD, and AWP.
- **f_2a (`src/models/hf_decoder_lora.py`)**: 4-bit NF4 FP16 QLoRA CausalLM sequence classifiers (`Qwen3-4B-Base`, `Gemma-2-9B` / `Llama-3.1-8B`) engineered for Kaggle NVIDIA T4x2 (`sm_75`).
- **f_2b (`src/features/proxy_surprisal.py`, `src/models/gbdt_trainer.py`)**: Frozen proxy-LLM Observer-Performer token-trajectory fingerprints (Binoculars X-PPL, Fast-DetectGPT conditional curvature, DetectLLM-LRR, TRACE transition dynamics) fed into LightGBM/CatBoost.
- **f_3 (`src/postprocess/calibration.py`)**: OOF Temperature Scaling + Balanced-NLL Simplex Stacking + Menon et al. (2021) Bayes-Optimal Logit Adjustment (invariant to unknown `pi_test`).
- **f_4 (`src/postprocess/transductive.py`)**: High-confidence semantic prompt clustering + Capacitated Rectangular Linear Sum Assignment (`sum_i Z_{ik} <= 1`) with slack safeguard.
- **Hard Guardrails (`src/guards.py`)**: Total-function text sanitization over `U \ X_clean` and read-back verified `submission.parquet` writer.

## Quick Verification
```bash
pytest -q tests/test_end_to_end.py
```

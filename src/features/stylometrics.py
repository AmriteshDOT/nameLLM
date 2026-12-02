"""Prompt-agnostic stylometric, typographic, and compressibility feature extractor.
Grounded in Stamatatos (2009), Meister et al. (2023) NGD, and Shaib et al. (2025) Compression Ratio."""
from __future__ import annotations
import math
import re
import zlib
from collections import Counter
import numpy as np
import pandas as pd

EM_DASH_RE = re.compile(r"—|--")
EN_DASH_RE = re.compile(r"–")
CURLY_QUOTE_RE = re.compile(r"[“”‘’]")
STRAIGHT_QUOTE_RE = re.compile(r"[\"\']")
WORD_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z]+)?")
SENT_SPLIT_RE = re.compile(r"[.!?]+(?:\s+|$)")
MARKDOWN_RE = re.compile(r"(\*\*|\*[^\s]|^#{1,6}\s|^[-*]\s|^\d+\.\s|`)", re.MULTILINE)
OXFORD_RE = re.compile(r",\s+and\s+")
UNSPACED_EM_DASH_RE = re.compile(r"\w—\w")

FUNCTION_WORDS: tuple[str, ...] = (
    "however", "moreover", "furthermore", "additionally", "nevertheless", "nonetheless",
    "ultimately", "essentially", "fundamentally", "notably", "crucially", "importantly",
    "indeed", "rather", "whereas", "while", "although", "though", "yet", "still",
    "perhaps", "likely", "might", "could", "would", "often", "typically", "generally",
    "therefore", "thus", "hence", "consequently", "accordingly", "meanwhile",
    "specifically", "particularly", "especially", "simply", "merely", "precisely",
    "both", "either", "neither", "whether", "because", "since", "unless", "until",
    "within", "through", "across", "beyond", "between", "among", "toward", "towards",
    "delve", "nuance", "nuanced", "tapestry", "intricate", "interplay", "paradigm",
    "landscape", "profound", "compelling", "resonate", "manifest", "underscore",
)


def _shannon_entropy(items: list[str]) -> float:
    if not items:
        return 0.0
    counts = Counter(items)
    n = float(len(items))
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def extract_single_stylometrics(text: str) -> dict[str, float]:
    n_chars = max(len(text), 1)
    words = WORD_RE.findall(text)
    words_lower = [w.lower() for w in words]
    n_words = max(len(words), 1)
    sents = [s.strip() for s in SENT_SPLIT_RE.split(text) if s.strip()]
    n_sents = max(len(sents), 1)
    sent_lens = [len(WORD_RE.findall(s)) for s in sents] or [0]
    word_lens = [len(w) for w in words] or [0]

    raw_bytes = text.encode("utf-8", errors="ignore")
    comp_bytes = zlib.compress(raw_bytes, level=6) if raw_bytes else b""
    compression_ratio = len(comp_bytes) / max(len(raw_bytes), 1)

    unique_words = len(set(words_lower))
    ttr = unique_words / n_words
    guiraud_r = unique_words / math.sqrt(n_words)
    bigrams = list(zip(words_lower, words_lower[1:]))
    trigrams = list(zip(words_lower, words_lower[1:], words_lower[2:]))
    bigram_div = len(set(bigrams)) / max(len(bigrams), 1)
    trigram_div = len(set(trigrams)) / max(len(trigrams), 1)

    w_counts = Counter(words_lower)
    hapax_ratio = sum(1 for c in w_counts.values() if c == 1) / n_words

    scale = 100.0 / n_words
    feats: dict[str, float] = {
        "log_chars": math.log1p(n_chars),
        "log_words": math.log1p(n_words),
        "n_sents": float(n_sents),
        "mean_word_len": float(np.mean(word_lens)),
        "std_word_len": float(np.std(word_lens)),
        "mean_sent_len": float(np.mean(sent_lens)),
        "std_sent_len": float(np.std(sent_lens)),
        "cv_sent_len": float(np.std(sent_lens) / max(np.mean(sent_lens), 1e-6)),
        "max_sent_len": float(np.max(sent_lens)),
        "min_sent_len": float(np.min(sent_lens)),
        "compression_ratio": float(compression_ratio),
        "ttr": float(ttr),
        "guiraud_r": float(guiraud_r),
        "bigram_div": float(bigram_div),
        "trigram_div": float(trigram_div),
        "hapax_ratio": float(hapax_ratio),
        "word_entropy": float(_shannon_entropy(words_lower)),
        "char_entropy": float(_shannon_entropy(list(text))),
        "upper_ratio": sum(1 for c in text if c.isupper()) / n_chars,
        "digit_ratio": sum(1 for c in text if c.isdigit()) / n_chars,
        "non_ascii_ratio": sum(1 for c in text if ord(c) > 127) / n_chars,
        "newline_rate": text.count("\n") * scale,
        "double_newline_rate": text.count("\n\n") * scale,
        "comma_rate": text.count(",") * scale,
        "semicolon_rate": text.count(";") * scale,
        "colon_rate": text.count(":") * scale,
        "em_dash_rate": len(EM_DASH_RE.findall(text)) * scale,
        "en_dash_rate": len(EN_DASH_RE.findall(text)) * scale,
        "hyphen_rate": text.count("-") * scale,
        "paren_rate": (text.count("(") + text.count(")")) * scale,
        "question_rate": text.count("?") * scale,
        "excl_rate": text.count("!") * scale,
        "ellipsis_rate": (text.count("...") + text.count("…")) * scale,
        "curly_quote_rate": len(CURLY_QUOTE_RE.findall(text)) * scale,
        "straight_quote_rate": len(STRAIGHT_QUOTE_RE.findall(text)) * scale,
        "markdown_rate": len(MARKDOWN_RE.findall(text)) * scale,
        "oxford_comma_proxy": len(OXFORD_RE.findall(text)) * scale,
        "starts_with_the": float(words_lower[0] == "the") if words_lower else 0.0,
        "ends_with_period": float(text.rstrip().endswith(".")),
        "spaced_em_dash": float(" — " in text),
        "unspaced_em_dash": float(bool(UNSPACED_EM_DASH_RE.search(text))),
    }

    for fw in FUNCTION_WORDS:
        feats[f"fw_{fw}"] = w_counts.get(fw, 0) * scale

    return feats


def build_stylometric_dataframe(texts: list[str]) -> pd.DataFrame:
    return pd.DataFrame([extract_single_stylometrics(t) for t in texts], dtype=np.float32)

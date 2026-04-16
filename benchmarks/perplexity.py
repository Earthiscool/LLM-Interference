"""
perplexity.py — WikiText-2 perplexity computation for both backends.

Perplexity measures how "surprised" a model is by real text.
Lower = better quality (the model assigns higher probability to real tokens).

Formula: PPL = exp(-1/N * Σ log P(token_i | token_0..i-1))

We use the first `n_tokens` of the WikiText-2 test split as a fixed,
reproducible evaluation corpus — the same text for every backend and
quantization level, ensuring direct comparability.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# Corpus loader
# ─────────────────────────────────────────────────────────────────────────────

_CORPUS_CACHE: Optional[str] = None

def load_wikitext2_corpus(n_tokens: int = 512) -> str:
    """
    Load and cache the WikiText-2 test split.
    Returns the first ~n_tokens worth of text (approximate, character-level trim).
    """
    global _CORPUS_CACHE
    if _CORPUS_CACHE is not None:
        return _CORPUS_CACHE

    from datasets import load_dataset
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test", trust_remote_code=True)

    # Concatenate non-empty rows
    full_text = "\n\n".join(row["text"] for row in ds if row["text"].strip())

    # Rough character trim: ~4 chars/token average for English
    char_limit = n_tokens * 4
    _CORPUS_CACHE = full_text[:char_limit]
    return _CORPUS_CACHE


# ─────────────────────────────────────────────────────────────────────────────
# llama-cpp-python perplexity
# ─────────────────────────────────────────────────────────────────────────────

def compute_perplexity_llama_cpp(llm, corpus: str) -> float:
    """
    Compute perplexity using llama-cpp-python's logprob API.

    We feed the corpus as a prompt with max_tokens=1 and echo=True to obtain
    the log-probabilities of each input token, then compute PPL from those.

    Note: llama-cpp-python exposes `logprobs` via the OpenAI-compatible
    create_completion API. Each returned token logprob is log P(token | context).
    """
    try:
        result = llm.create_completion(
            prompt=corpus,
            max_tokens=1,
            logprobs=5,
            echo=True,
            temperature=0.0,
        )

        token_logprobs = result["choices"][0].get("logprobs", {}).get("token_logprobs", [])

        # Filter None entries (first token has no context, logprob is None)
        valid_logprobs = [lp for lp in token_logprobs if lp is not None]

        if not valid_logprobs:
            return float("nan")

        avg_neg_log_prob = -sum(valid_logprobs) / len(valid_logprobs)
        return math.exp(avg_neg_log_prob)

    except Exception as exc:
        print(f"  [perplexity] llama.cpp PPL failed: {exc}")
        return float("nan")


# ─────────────────────────────────────────────────────────────────────────────
# MLX perplexity
# ─────────────────────────────────────────────────────────────────────────────

def compute_perplexity_mlx(model, tokenizer, corpus: str) -> float:
    """
    Compute perplexity using MLX.

    We tokenize the corpus, run a forward pass, and compute cross-entropy
    between logits and the shifted token sequence.
    """
    try:
        import mlx.core as mx
        import mlx.nn as nn

        # Tokenise
        encoded = tokenizer.encode(corpus)
        if len(encoded) < 2:
            return float("nan")

        tokens = mx.array(encoded)[None]  # (1, seq_len)

        # Forward pass — suppress verbose output
        logits = model(tokens)                # (1, seq_len, vocab_size)

        # Shift: predict token[i+1] from token[0..i]
        shift_logits = logits[0, :-1, :]     # (seq_len-1, vocab_size)
        shift_labels = tokens[0, 1:]         # (seq_len-1,)

        # Cross-entropy per token
        log_probs = nn.log_softmax(shift_logits, axis=-1)
        token_log_probs = log_probs[mx.arange(shift_labels.shape[0]), shift_labels]

        avg_neg_log_prob = float(-mx.mean(token_log_probs).item())
        return math.exp(avg_neg_log_prob)

    except Exception as exc:
        print(f"  [perplexity] MLX PPL failed: {exc}")
        return float("nan")

"""Pricing and token counting utilities.

This module exposes MODEL_PRICING, token counting and cost calculation
so that the UI (`app.py`) can remain minimal and import these helpers
without creating circular imports.
"""
from typing import Dict
import tiktoken
from transformers import AutoTokenizer


MODEL_PRICING: Dict[str, Dict] = {
    "gpt-4o": {
        "cost_per_m": 2.50,
        "tokenizer_type": "openai",
        "encoding": "o200k_base",
        "description": "Genel amaçlı, dengeli kalite ve performans",
    },
    "gpt-3.5-turbo": {
        "cost_per_m": 0.50,
        "tokenizer_type": "openai",
        "encoding": "cl100k_base",
        "description": "Düşük maliyetli ve hızlı temel kullanım",
    },
    "llama-3-8b": {
        "cost_per_m": 0.15,
        "tokenizer_type": "huggingface",
        "repo": "meta-llama/Meta-Llama-3-8B",
        "description": "Açık kaynaklı, düşük maliyetli alternatif",
    },
    "claude-3-5-sonnet": {
        "cost_per_m": 3.00,
        "tokenizer_type": "openai",
        "encoding": "cl100k_base",
        "description": "Yüksek kalite, uzun bağlam ve kod üretimi",
    },
}


def count_tokens(text: str, model_name: str) -> int:
    if not text:
        return 0
    model_meta = MODEL_PRICING[model_name]
    if model_meta["tokenizer_type"] == "openai":
        encoding = tiktoken.get_encoding(model_meta["encoding"])
        return len(encoding.encode(text))

    if model_meta["tokenizer_type"] == "huggingface":
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_meta["repo"])
            return len(tokenizer.encode(text))
        except Exception:
            return int(len(text.split()) * 1.3)

    return 0


def calculate_cost(token_count: int, model_name: str) -> float:
    cost_per_m = MODEL_PRICING[model_name]["cost_per_m"]
    return (token_count / 1_000_000) * cost_per_m


def get_model_pricing():
    return MODEL_PRICING


def estimate_cost_for_text(text: str, model_name: str) -> float:
    tokens = count_tokens(text, model_name)
    return calculate_cost(tokens, model_name)

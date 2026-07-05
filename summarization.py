from typing import Optional
from app import get_local_summarization_pipeline

# Wrappers for summarization utilities

def get_pipeline():
    return get_local_summarization_pipeline()


def summarize_text(text: str, max_length: int = 120, min_length: int = 40) -> Optional[str]:
    pipeline = get_pipeline()
    if not pipeline:
        return None
    try:
        out = pipeline(text, max_length=max_length, min_length=min_length, do_sample=False)
        return out[0]["summary_text"].strip()
    except Exception:
        return None

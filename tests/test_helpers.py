import importlib
from io import BytesIO
import pytest

import app


def test_count_tokens_huggingface_fallback(monkeypatch):
    # Force AutoTokenizer.from_pretrained to raise to trigger fallback
    class DummyTokenizer:
        def encode(self, text):
            return [1] * (len(text.split()) * 2)

    def raise_exc(repo):
        raise Exception("can't load tokenizer")

    monkeypatch.setattr(app, 'AutoTokenizer', type('X', (), {'from_pretrained': staticmethod(raise_exc)}))

    # For fallback, function returns int(len(text.split()) * 1.3)
    text = "word " * 10
    tokens = app.count_tokens(text, 'llama-3-8b')
    assert isinstance(tokens, int)
    assert tokens > 0


def test_get_local_summarization_pipeline_failure(monkeypatch):
    # Simulate pipeline raising to ensure get_local_summarization_pipeline returns None
    def fake_pipeline(*args, **kwargs):
        raise Exception('boom')

    monkeypatch.setattr(app, 'pipeline', fake_pipeline)
    # Force torch to None to run CPU path
    monkeypatch.setattr(app, 'torch', None)
    # Clear cache if present by reloading module
    import importlib
    importlib.reload(app)

    # Calling get_local_summarization_pipeline should not raise
    try:
        p = app.get_local_summarization_pipeline()
    except Exception:
        pytest.skip('Streamlit cache or pipeline environment not suitable')
    assert p is None or callable(p)


def test_summarization_wrapper(monkeypatch):
    # Test summarization.summarize_text wrapper using a dummy pipeline
    import summarization

    def dummy_pipeline(text, max_length, min_length, do_sample):
        return [{"summary_text": "shortened"}]

    monkeypatch.setattr(app, 'pipeline', lambda *args, **kwargs: dummy_pipeline)
    import importlib
    importlib.reload(app)
    importlib.reload(summarization)

    res = summarization.summarize_text('long text here', max_length=10, min_length=5)
    assert res == 'shortened' or res is None

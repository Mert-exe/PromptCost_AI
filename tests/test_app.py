import base64
import importlib.util
import os
import tempfile
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "app.py"

spec = importlib.util.spec_from_file_location("prompt_cost_ai", MODULE_PATH)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_calculate_cost_uses_model_pricing():
    assert module.calculate_cost(1_000_000, "gpt-4o") == 2.5


def test_optimize_prompt_removes_extra_whitespace():
    result = module.optimize_prompt("Merhaba    dünya   test")
    assert result["optimized_text"] == "Merhaba dünya test"
    assert any("boşluk" in item.lower() for item in result["suggestions"])


def test_recommend_model_prefers_reasoning_for_complex_tasks():
    recommendation = module.recommend_model("complex_reasoning")
    assert recommendation["model_name"] == "gpt-4o"
    assert recommendation["reason"]


def test_estimate_image_cost_returns_tokens_and_cost():
    image_bytes = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAACklEQVR4nGMAAIAAeIhvAAAAAElFTkSuQmCC"
    )
    result = module.estimate_image_cost(image_bytes, "gpt-4o")
    assert result["estimated_tokens"] > 0
    assert result["estimated_cost"] > 0


def test_build_rag_simulation_returns_chunks_and_cost():
    document_text = " ".join([f"Bu bir örnek belge parçasıdır. " * 3 for _ in range(8)])
    result = module.build_rag_simulation(document_text, "gpt-4o", chunk_size=80, retrieved_chunk_count=5)
    assert result["chunk_count"] > 1
    assert result["retrieved_chunk_count"] == 5
    assert result["estimated_cost_per_query"] > 0


def test_build_rag_simulation_handles_empty_input():
    result = module.build_rag_simulation("", "gpt-4o")
    assert result["tokens_per_query"] == 0


def test_compress_prompt_reduces_length():
    original = "Lütfen, lütfen bu uzun ve gereksiz açıklamayı çok daha kısa ve net bir şekilde yazın. Lütfen çok fazla dolgu kelime kullanmayın."
    result = module.compress_prompt(original)
    assert len(result["compressed_text"].split()) < len(original.split())
    assert result["compression_ratio"] > 0


def test_extract_pdf_text_returns_text_from_simple_pdf():
    from PyPDF2 import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    pdf_bytes = BytesIO()
    writer.write(pdf_bytes)
    result = module.extract_pdf_text(pdf_bytes.getvalue())
    assert isinstance(result, str)


def test_estimate_api_cost_returns_total_cost():
    result = module.estimate_api_cost("gpt-4o", 1000, 500)
    assert result["total_cost"] > 0


def test_auth_and_storage_work_with_sqlite_db():
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = os.path.join(tmp_dir, "test.db")
        module.init_db(db_path)
        module.create_user("demo", "demo123", db_path=db_path)
        user = module.authenticate_user("demo", "demo123", db_path=db_path)
        assert user is not None
        module.add_analysis_record(user["id"], "text", "gpt-4o", 100, 0.01, "Hello", db_path=db_path)
        records = module.get_user_records(user["id"], db_path=db_path)
        assert len(records) == 1


def test_csv_export_contains_rows():
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = os.path.join(tmp_dir, "test.csv.db")
        module.init_db(db_path)
        module.create_user("admin", "admin123", role="admin", db_path=db_path)
        user = module.authenticate_user("admin", "admin123", db_path=db_path)
        module.add_analysis_record(user["id"], "api", "gpt-4o", 50, 0.02, "Example", db_path=db_path)
        csv_content = module.export_records_to_csv(module.get_user_records(user["id"], db_path=db_path))
        assert "type,model,tokens,cost" in csv_content
        assert "api" in csv_content


def test_build_provider_request_for_openai():
    request = module.build_provider_request("openai", "fake-key", "gpt-4o", "Hello")
    assert request["url"].startswith("https://api.openai.com")
    assert request["headers"]["Authorization"].startswith("Bearer")


def test_build_prompt_templates_returns_default_templates():
    templates = module.build_prompt_templates()
    assert "Analiz" in templates
    assert "Kod" in templates
    assert "Rapor" in templates


def test_summarize_rag_from_pdf_returns_excerpt():
    from PyPDF2 import PdfWriter

    writer = PdfWriter()
    page = writer.add_blank_page(width=72, height=72)
    writer.add_blank_page(width=72, height=72)
    pdf_bytes = BytesIO()
    writer.write(pdf_bytes)
    summary = module.summarize_rag_from_pdf(pdf_bytes.getvalue())
    assert isinstance(summary, str)

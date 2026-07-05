import json
import os
import re
import sqlite3
from io import BytesIO
from typing import Dict, List

import pandas as pd
import requests
import streamlit as st
import tiktoken
from PIL import Image
from pypdf import PdfReader
from transformers import AutoTokenizer, pipeline
from werkzeug.security import check_password_hash, generate_password_hash

try:
    import torch
except ImportError:
    torch = None

# 1 Milyon Token Başına Maliyet Matrisi (Girdi / Input Cost)
MODEL_PRICING = {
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
    """Giriş metninin seçilen modele göre token sayısını döner."""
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
    """Token sayısına göre dolar cinsinden maliyet hesaplar."""
    cost_per_m = MODEL_PRICING[model_name]["cost_per_m"]
    return (token_count / 1_000_000) * cost_per_m


def optimize_prompt(text: str) -> dict:
    """Prompt içindeki gereksiz karakterleri ve dolgu kelimelerini tespit eder."""
    if text.strip() == "":
        return {"optimized_text": "", "suggestions": ["Lütfen bir metin girin."]}

    suggestions = []
    cleaned_text = text

    if re.search(r"\s{2,}", text):
        suggestions.append("💡 Metinde gereksiz boşluklar var. Sistem bunları otomatik temizledi.")
        cleaned_text = re.sub(r"\s+", " ", text).strip()

    stop_words = ["bir", "ve", "ile", "için", "gibi", "kadar", "olan", "bence", "zaten"]
    words = cleaned_text.lower().split()
    found_stops = sorted(set(w for w in words if w in stop_words))

    if found_stops:
        suggestions.append(
            "✂️ Şu kelimeleri silerseniz anlam çok bozulmadan token tasarrufu yapabilirsiniz: "
            + ", ".join(found_stops)
        )

    return {"optimized_text": cleaned_text, "suggestions": suggestions}


def recommend_model(task_type: str) -> Dict[str, str]:
    """Kullanıcı görevine göre model önerisi verir."""
    mapping = {
        "complex_reasoning": {
            "model_name": "gpt-4o",
            "reason": "Zor mantık, çok adımlı akıl yürütme ve yüksek kalite gerektirir.",
        },
        "budget": {
            "model_name": "gpt-3.5-turbo",
            "reason": "Düşük maliyet ve hızlı yanıt için uygundur.",
        },
        "code": {
            "model_name": "claude-3-5-sonnet",
            "reason": "Kod üretimi ve uzun bağlam işleme için güçlü bir seçimdir.",
        },
        "open_source": {
            "model_name": "llama-3-8b",
            "reason": "Açık kaynaklı bir alternatif arıyorsanız uygundur.",
        },
    }
    return mapping.get(task_type, mapping["complex_reasoning"])


def estimate_image_cost(image_bytes: bytes, model_name: str) -> Dict[str, float]:
    """Görselin yüksek/ düşük detay kuralına göre token ve maliyet tahmini yapar."""
    image = Image.open(BytesIO(image_bytes))
    width, height = image.size
    max_side = max(width, height)
    min_side = min(width, height)

    if max_side > 2048 or min_side > 768:
        detail_level = "low"
    else:
        detail_level = "high"

    estimated_tokens = 85 if detail_level == "high" else 65
    estimated_cost = calculate_cost(estimated_tokens, model_name)

    return {
        "detail_level": detail_level,
        "estimated_tokens": estimated_tokens,
        "estimated_cost": estimated_cost,
        "width": width,
        "height": height,
    }


def build_rag_simulation(document_text: str, model_name: str, chunk_size: int = 500, retrieved_chunk_count: int = 5) -> Dict[str, float]:
    """Doküman parçaları üzerinden RAG maliyet simülasyonu yapar."""
    if not document_text.strip():
        return {
            "chunk_count": 0,
            "retrieved_chunk_count": retrieved_chunk_count,
            "estimated_cost_per_query": 0.0,
            "tokens_per_query": 0,
        }

    words = document_text.split()
    chunk_count = max(1, len(words) // chunk_size + (1 if len(words) % chunk_size else 0))
    tokens_per_chunk = 250
    total_tokens = retrieved_chunk_count * tokens_per_chunk
    estimated_cost_per_query = calculate_cost(total_tokens, model_name)

    return {
        "chunk_count": chunk_count,
        "retrieved_chunk_count": retrieved_chunk_count,
        "estimated_cost_per_query": estimated_cost_per_query,
        "tokens_per_query": total_tokens,
    }


@st.cache_resource
def get_local_summarization_pipeline():
    device = 0 if torch is not None and torch.cuda.is_available() else -1
    try:
        return pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", device=device)
    except Exception:
        return None


def compress_prompt(text: str) -> Dict[str, float]:
    """Prompt'u anlamını koruyarak daha kısa hale getirmeye çalışır."""
    if not text.strip():
        return {"compressed_text": "", "compression_ratio": 0.0, "original_tokens": 0, "compressed_tokens": 0}

    cleaned = re.sub(r"\s+", " ", text).strip()
    summarizer = get_local_summarization_pipeline()
    if summarizer and len(cleaned.split()) > 20:
        try:
            compressed = summarizer(cleaned, max_length=120, min_length=40, do_sample=False)
            compressed = compressed[0]["summary_text"].strip()
        except Exception:
            compressed = None
    else:
        compressed = None

    if not compressed:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", cleaned) if s.strip()]
        compressed = " ".join(sentences[: max(1, len(sentences) // 2)])

    original_tokens = count_tokens(text, "gpt-3.5-turbo")
    compressed_tokens = count_tokens(compressed, "gpt-3.5-turbo")
    ratio = 1 - (compressed_tokens / original_tokens) if original_tokens else 0.0

    return {
        "compressed_text": compressed,
        "compression_ratio": ratio,
        "original_tokens": original_tokens,
        "compressed_tokens": compressed_tokens,
    }


def extract_pdf_text(pdf_bytes: bytes) -> str:
    """PDF dosyasından metin çıkarır."""
    reader = PdfReader(BytesIO(pdf_bytes))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages).strip()


def estimate_api_cost(model_name: str, input_tokens: int, output_tokens: int = 0) -> Dict[str, float]:
    """Temel API maliyet tahmini yapar."""
    pricing = {
        "gpt-4o": {"input": 2.5 / 1_000_000, "output": 10.0 / 1_000_000},
        "gpt-3.5-turbo": {"input": 0.5 / 1_000_000, "output": 1.5 / 1_000_000},
        "claude-3-5-sonnet": {"input": 3.0 / 1_000_000, "output": 15.0 / 1_000_000},
    }
    pricing_info = pricing.get(model_name, pricing["gpt-3.5-turbo"])
    total_cost = (input_tokens * pricing_info["input"]) + (output_tokens * pricing_info["output"])
    return {
        "input_cost": input_tokens * pricing_info["input"],
        "output_cost": output_tokens * pricing_info["output"],
        "total_cost": total_cost,
    }


def get_storage_path() -> str:
    return os.path.join(os.path.dirname(__file__), "history.json")


def load_history() -> List[Dict]:
    if not os.path.exists(get_storage_path()):
        return []
    with open(get_storage_path(), "r", encoding="utf-8") as file:
        return json.load(file)


def save_history(entry: Dict) -> None:
    history = load_history()
    history.append(entry)
    with open(get_storage_path(), "w", encoding="utf-8") as file:
        json.dump(history, file, ensure_ascii=False, indent=2)


def build_prompt_templates() -> Dict[str, str]:
    return {
        "Analiz": "Aşağıdaki metni kısa, net ve aksiyon odaklı bir şekilde özetle.",
        "Kod": "Bu kodu güvenli, temiz ve optimize edilmiş bir şekilde açıklayarak refactor et.",
        "Rapor": "Bu raporu yönetici odaklı, kısa ve anlaşılır bir özet halinde hazırla.",
    }


def summarize_rag_from_pdf(pdf_bytes: bytes) -> str:
    text = extract_pdf_text(pdf_bytes)
    if not text:
        return "PDF içeriği çıkarılamadı."

    summarizer = get_local_summarization_pipeline()
    truncated_text = text if len(text) < 3000 else text[:3000]
    if summarizer and len(truncated_text.split()) > 20:
        try:
            summary = summarizer(truncated_text, max_length=150, min_length=60, do_sample=False)
            return summary[0]["summary_text"].strip()
        except Exception:
            pass

    sentences = re.split(r"(?<=[.!?])\s+", text)
    return " ".join(sentences[:3]).strip()


def init_db(db_path: str | None = None) -> str:
    db_file = db_path or os.path.join(os.path.dirname(__file__), "app.db")
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user'
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS analysis_records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            type TEXT NOT NULL,
            model TEXT NOT NULL,
            tokens INTEGER NOT NULL,
            cost REAL NOT NULL,
            prompt TEXT NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS login_attempts (
            username TEXT PRIMARY KEY,
            attempts INTEGER NOT NULL DEFAULT 0,
            last_attempt INTEGER
        )
        """
    )
    conn.commit()
    conn.close()
    return db_file


def create_user(username: str, password: str, role: str = "user", db_path: str | None = None) -> Dict | None:
    db_file = init_db(db_path)
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    try:
        password_hash = generate_password_hash(password)
        cursor.execute("INSERT INTO users (username, password, role) VALUES (?, ?, ?)", (username, password_hash, role))
        conn.commit()
        user_id = cursor.lastrowid
        conn.close()
        return {"id": user_id, "username": username, "role": role}
    except sqlite3.IntegrityError:
        conn.close()
        return None


def record_login_attempt(username: str, success: bool, db_path: str | None = None) -> None:
    db_file = init_db(db_path)
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    if success:
        cursor.execute("DELETE FROM login_attempts WHERE username=?", (username,))
    else:
        cursor.execute("SELECT attempts FROM login_attempts WHERE username=?", (username,))
        row = cursor.fetchone()
        if row:
            attempts = row[0] + 1
            cursor.execute("UPDATE login_attempts SET attempts=?, last_attempt=strftime('%s','now') WHERE username=?", (attempts, username))
        else:
            cursor.execute("INSERT INTO login_attempts (username, attempts, last_attempt) VALUES (?, ?, strftime('%s','now'))", (username, 1))
    conn.commit()
    conn.close()


def is_account_locked(username: str, db_path: str | None = None, max_attempts: int = 5, lock_window_seconds: int = 900) -> bool:
    db_file = init_db(db_path)
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute("SELECT attempts, last_attempt FROM login_attempts WHERE username=?", (username,))
    row = cursor.fetchone()
    conn.close()
    if not row:
        return False
    attempts, last_attempt = row
    try:
        last = int(last_attempt) if last_attempt is not None else 0
    except Exception:
        last = 0
    from time import time

    if attempts >= max_attempts and (time() - last) < lock_window_seconds:
        return True
    return False


# Simple in-memory rate limiter (per-session/process). For production use Redis or similar.
RATE_LIMITS: dict = {}


def check_rate_limit(user_id: int, action: str = "default", window_seconds: int = 60, max_calls: int = 30) -> bool:
    key = f"{user_id}:{action}"
    from time import time

    now = int(time())
    calls = RATE_LIMITS.get(key, [])
    # remove expired
    calls = [t for t in calls if now - t < window_seconds]
    if len(calls) >= max_calls:
        RATE_LIMITS[key] = calls
        return True
    calls.append(now)
    RATE_LIMITS[key] = calls
    return False


def authenticate_user(username: str, password: str, db_path: str | None = None) -> Dict | None:
    # Respect account lock state
    if is_account_locked(username, db_path=db_path):
        return None
    db_file = init_db(db_path)
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute("SELECT id, username, role, password FROM users WHERE username=?", (username,))
    row = cursor.fetchone()
    if row and check_password_hash(row[3], password):
        conn.close()
        # reset failure counter on success
        record_login_attempt(username, True, db_path=db_path)
        return {"id": row[0], "username": row[1], "role": row[2]}
    else:
        conn.close()
        # record failed attempt
        record_login_attempt(username, False, db_path=db_path)
        return None


def add_analysis_record(user_id: int, analysis_type: str, model: str, tokens: int, cost: float, prompt: str, db_path: str | None = None) -> None:
    db_file = init_db(db_path)
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO analysis_records (user_id, type, model, tokens, cost, prompt) VALUES (?, ?, ?, ?, ?, ?)",
        (user_id, analysis_type, model, tokens, cost, prompt),
    )
    conn.commit()
    conn.close()


def get_user_records(user_id: int, db_path: str | None = None) -> List[Dict]:
    db_file = init_db(db_path)
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute(
        "SELECT type, model, tokens, cost, prompt, created_at FROM analysis_records WHERE user_id=? ORDER BY id DESC",
        (user_id,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [
        {"type": row[0], "model": row[1], "tokens": row[2], "cost": row[3], "prompt": row[4], "created_at": row[5]}
        for row in rows
    ]


def export_records_to_csv(records: List[Dict]) -> str:
    df = pd.DataFrame(records)
    if df.empty:
        df = pd.DataFrame(columns=["type", "model", "tokens", "cost"])
    return df.to_csv(index=False)


def build_provider_request(provider: str, api_key: str, model: str, prompt: str) -> Dict:
    if provider == "openai":
        return {
            "url": "https://api.openai.com/v1/chat/completions",
            "headers": {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            "payload": {"model": model, "messages": [{"role": "user", "content": prompt}]},
        }
    return {"url": "", "headers": {}, "payload": {}}


def render_dashboard() -> None:
    st.set_page_config(page_title="PromptCost AI", page_icon="🤖", layout="wide")
    st.markdown(
        """
        <div style="background: linear-gradient(90deg, #0f172a 0%, #2563eb 100%); padding: 20px; border-radius: 16px; color: white; margin-bottom: 18px;">
            <h1 style="margin:0; font-size:2rem;">PromptCost AI</h1>
            <p style="margin:6px 0 0 0; font-size:1rem; opacity:0.95;">AI maliyetlerini optimize edin, prompt'ları sıkıştırın ve kurumsal bir çalışma akışı oluşturun.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Bu panel, prompt optimizasyonu, görsel maliyet tahmini, RAG simülasyonu, API maliyet analizi ve geçmiş kayıtları tek bir yerde sunar.")

    db_path = init_db()

    if "user" not in st.session_state:
        st.session_state.user = None

    with st.sidebar:
        st.header("🔐 Kimlik")
        if st.session_state.user is None:
            username = st.text_input("Kullanıcı adı")
            password = st.text_input("Şifre", type="password")
            if st.button("Giriş Yap"):
                if not username.strip() or not password.strip():
                    st.error("Kullanıcı adı ve şifre boş bırakılamaz.")
                else:
                    user = authenticate_user(username.strip(), password.strip(), db_path=db_path)
                    if user:
                        st.session_state.user = user
                        st.success("Giriş başarılı")
                    else:
                        st.error("Kullanıcı adı veya şifre hatalı")
            if st.button("Kayıt Ol"):
                if not username.strip() or not password.strip():
                    st.error("Kullanıcı adı ve şifre boş bırakılamaz.")
                else:
                    created = create_user(username.strip(), password.strip(), db_path=db_path)
                    if created:
                        st.success("Kayıt başarılı. Şimdi giriş yapabilirsiniz.")
                    else:
                        st.warning("Bu kullanıcı adı zaten kullanımda.")
        else:
            st.success(f"Hoş geldin {st.session_state.user['username']}")
            if st.button("Çıkış"):
                st.session_state.user = None

        st.divider()
        st.header("⚙️ Model Seçimi")
        model_name = st.selectbox("Hedef model", list(MODEL_PRICING.keys()))
        task_type = st.selectbox(
            "Kullanım senaryosu",
            ["complex_reasoning", "budget", "code", "open_source"],
            format_func=lambda value: {
                "complex_reasoning": "Zor mantık / analitik görev",
                "budget": "Düşük maliyet",
                "code": "Kod üretimi",
                "open_source": "Açık kaynak",
            }[value],
        )

        recommendation = recommend_model(task_type)
        st.info(f"Önerilen model: {recommendation['model_name']} — {recommendation['reason']}")
        st.caption("Bu seçim, maliyet/performans dengesi için önerilen modeli belirler.")

    if st.session_state.user is None:
        st.info("Özellikleri kullanmak için giriş yapın veya kayıt olun. Bu bölüm, kullanıcı odaklı bir AI maliyet yönetimi deneyimi sunar.")
        return

    tab_text, tab_image, tab_rag, tab_compress, tab_api, tab_dashboard, tab_admin = st.tabs(["📝 Metin Prompt", "🖼️ Görsel Maliyeti", "📄 RAG Simülasyonu", "✂️ Prompt Sıkıştırma", "🔌 API Maliyeti", "📊 Dashboard", "🛡️ Admin"])

    with tab_text:
        st.info("Bu bölümde bir prompt'u analiz eder, gereksiz ifadeleri temizler ve model bazlı token/maliyet tahmini yapar. Amaç, aynı anlamı koruyarak daha verimli ve daha düşük maliyetli bir istekte bulunmaktır.")
        with st.expander("Nasıl kullanılır?", expanded=False):
            st.markdown("1. Prompt metnini yazın.\n2. İsterseniz hazır şablon ekleyin.\n3. Analiz Et butonuna basın.\n4. Sonuç olarak token ve maliyet tahminini görün.")
        prompt_text = st.text_area("Prompt metni", height=220, placeholder="Prompt'unuzu buraya yazın...")
        selected_template = st.selectbox("Prompt şablonu", list(build_prompt_templates().keys()))
        if st.button("Şablonu Ekle", key="apply_template"):
            template_map = build_prompt_templates()
            st.session_state.prompt_text = template_map[selected_template]

        if "prompt_text" in st.session_state:
            prompt_text = st.session_state.prompt_text

        if st.button("Analiz Et", key="analyze_text"):
            with st.spinner("Analiz ediliyor..."):
                optimized = optimize_prompt(prompt_text)
                token_count = count_tokens(optimized["optimized_text"], model_name)
                estimated_cost = calculate_cost(token_count, model_name)

                st.subheader("Sonuç")
                st.write(f"Token sayısı: {token_count}")
                st.write(f"Tahmini maliyet: ${estimated_cost:.6f}")
                st.write(f"Model: {model_name}")

                if optimized["suggestions"]:
                    st.success("Öneriler")
                    for item in optimized["suggestions"]:
                        st.write(item)

                st.code(optimized["optimized_text"], language="text")

                add_analysis_record(
                    st.session_state.user["id"],
                    "text",
                    model_name,
                    token_count,
                    estimated_cost,
                    optimized["optimized_text"],
                    db_path=db_path,
                )

    with tab_image:
        st.info("Görsel tabı, yüklenen bir görselin boyutuna ve detay düzeyine göre tahmini token kullanımını hesaplar. Bu yaklaşım, vision-capable modellerde görsel işleme maliyetini anlamak için kullanılır.")
        with st.expander("Nasıl kullanılır?", expanded=False):
            st.markdown("1. Bir görsel yükleyin.\n2. Görselin boyut ve detay bilgilerini inceleyin.\n3. Tahmini token ve maliyeti görün.")
        uploaded_image = st.file_uploader("Bir görsel yükleyin", type=["png", "jpg", "jpeg"])
        if uploaded_image is not None:
            image_bytes = uploaded_image.getvalue()
            image_result = estimate_image_cost(image_bytes, model_name)
            st.image(image_bytes, caption=uploaded_image.name, use_container_width=True)
            st.metric("Görsel boyutu", f"{image_result['width']}x{image_result['height']}")
            st.metric("Tahmini detay düzeyi", image_result["detail_level"])
            st.metric("Tahmini token", image_result["estimated_tokens"])
            st.metric("Tahmini maliyet", f"${image_result['estimated_cost']:.6f}")

    with tab_rag:
        st.info("RAG, 'Retrieval-Augmented Generation' yani erişim destekli üretim anlamına gelir. Bu panelde bir dokümandan ilgili parçalar alınır, benzetilmiş bir retrieval adımı uygulanır ve her sorgu için tahmini token ve maliyet hesaplanır.")
        with st.expander("Nasıl kullanılır?", expanded=False):
            st.markdown("1. Doküman metnini yapıştırın veya PDF yükleyin.\n2. RAG simülasyonunu başlatın.\n3. Parça sayısı, sorgu başına token ve maliyet değerlerini görün.")
        rag_text = st.text_area("Doküman metni veya PDF içeriği", height=220, placeholder="RAG simülasyonu için doküman metnini yapıştırın...")
        uploaded_pdf = st.file_uploader("PDF yükleyin", type=["pdf"], key="rag_pdf")
        if uploaded_pdf is not None:
            pdf_bytes = uploaded_pdf.getvalue()
            rag_text = extract_pdf_text(pdf_bytes)
            st.success("PDF metni başarıyla okundu.")

        if st.button("RAG Simülasyonu Yap", key="rag_sim"):
            rag_result = build_rag_simulation(rag_text, model_name)
            st.metric("Parça sayısı", rag_result["chunk_count"])
            st.metric("Çekilen parça sayısı", rag_result["retrieved_chunk_count"])
            st.metric("Soru başına token", rag_result["tokens_per_query"])
            st.metric("Soru başına maliyet", f"${rag_result['estimated_cost_per_query']:.6f}")

            if uploaded_pdf is not None:
                summary = summarize_rag_from_pdf(uploaded_pdf.getvalue())
                st.subheader("PDF’den otomatik özet")
                st.write(summary)

                add_analysis_record(
                    st.session_state.user["id"],
                    "rag",
                    model_name,
                    rag_result["tokens_per_query"],
                    rag_result["estimated_cost_per_query"],
                    summary,
                    db_path=db_path,
                )

    with tab_compress:
        st.info("Prompt sıkıştırma, aynı mesajı daha az token ile ifade etmeyi hedefler. Bu bölümde gereksiz tekrarlar azaltılır, anlam korunur ve daha verimli bir istemci isteği elde edilir.")
        with st.expander("Nasıl kullanılır?", expanded=False):
            st.markdown("1. Uzun bir prompt yazın.\n2. Sıkıştır butonuna basın.\n3. Orijinal ve sıkıştırılmış token sayılarını karşılaştırın.")
        compress_text = st.text_area("Sıkıştırılacak prompt", height=220, placeholder="Uzun prompt'u buraya yazın...")
        if st.button("Sıkıştır", key="compress_prompt"):
            compression_result = compress_prompt(compress_text)
            st.metric("Orijinal token", compression_result["original_tokens"])
            st.metric("Sıkıştırılmış token", compression_result["compressed_tokens"])
            st.metric("Sıkıştırma oranı", f"{compression_result['compression_ratio']:.2%}")
            st.text_area("Sıkıştırılmış metin", compression_result["compressed_text"], height=180)

    with tab_api:
        st.info("API maliyeti hesaplaması, bir isteğin girdi ve çıktı token sayısını model fiyatlandırmasına göre değerlendirir. Böylece gerçek bir API çağrısının maliyeti önceden tahmin edilebilir.")
        with st.expander("Nasıl kullanılır?", expanded=False):
            st.markdown("1. API modelini seçin.\n2. Girdi ve çıktı token sayılarını girin.\n3. Maliyet Tahmini Yap butonuna basın.")
        api_provider = st.selectbox("API sağlayıcısı", ["openai"], key="api_provider")
        api_model = st.selectbox("API modeli", ["gpt-4o", "gpt-3.5-turbo", "claude-3-5-sonnet"], key="api_model")
        api_key = st.text_input("API anahtarı (sadece gösterim için)", type="password", placeholder="sk-...", key="api_key")
        api_input = st.number_input("Girdi token sayısı", min_value=0, step=100)
        api_output = st.number_input("Çıktı token sayısı", min_value=0, step=100)
        if st.button("Maliyet Tahmini Yap", key="api_cost"):
            api_result = estimate_api_cost(api_model, int(api_input), int(api_output))
            st.metric("Girdi maliyeti", f"${api_result['input_cost']:.6f}")
            st.metric("Çıktı maliyeti", f"${api_result['output_cost']:.6f}")
            st.metric("Toplam maliyet", f"${api_result['total_cost']:.6f}")

            request_data = build_provider_request(api_provider, api_key or "REPLACE_WITH_KEY", api_model, "Örnek prompt")
            request_data["headers"]["Authorization"] = "Bearer [REDACTED]"
            st.subheader("Oluşturulan API isteği")
            st.code(json.dumps(request_data, indent=2), language="json")

            add_analysis_record(
                st.session_state.user["id"],
                "api",
                api_model,
                int(api_input + api_output),
                api_result["total_cost"],
                "API maliyet tahmini",
                db_path=db_path,
            )

    with tab_dashboard:
        st.info("Dashboard, yaptığınız analizleri geçmişe kaydeder ve maliyetleri görsel olarak özetler. Böylece hangi senaryolarda ne kadar harcadığınızı takip edebilirsiniz.")
        with st.expander("Nasıl kullanılır?", expanded=False):
            st.markdown("1. Daha önce yaptığınız analizleri görün.\n2. Maliyet grafiğini inceleyin.\n3. CSV olarak indirerek dışa aktarın.")
        history = get_user_records(st.session_state.user["id"], db_path=db_path)
        if history:
            df = pd.DataFrame(history)
            st.subheader("Maliyet grafiği")
            chart_data = df[["type", "cost"]].groupby("type").sum().reset_index()
            st.bar_chart(chart_data.set_index("type"))

            st.subheader("Geçmiş analizler")
            st.dataframe(df[["type", "model", "tokens", "cost", "created_at"]], use_container_width=True)

            csv_content = export_records_to_csv(history)
            st.download_button("CSV Olarak İndir", csv_content, file_name="analizler.csv", mime="text/csv")
        else:
            st.info("Henüz kayıt yok. Analiz yaparak geçmiş oluşturabilirsiniz.")

    with tab_admin:
        st.info("Admin paneli, kullanıcılar ve analiz kayıtları üzerinde inceleme yapmanıza olanak tanır. Bu bölüm yalnızca yetkili kullanıcılar için görünür.")
        with st.expander("Nasıl kullanılır?", expanded=False):
            st.markdown("1. Admin hesabı ile giriş yapın.\n2. Kullanıcı ve kayıt listelerini inceleyin.\n3. İzleme ve raporlama için verileri görüntüleyin.")
        if st.session_state.user["role"] == "admin":
            st.subheader("Admin Panel")
            st.caption("Tüm kullanıcılar ve analiz kayıtları burada görüntülenir.")
            conn = sqlite3.connect(db_path)
            users_df = pd.read_sql_query("SELECT id, username, role FROM users ORDER BY id", conn)
            records_df = pd.read_sql_query("SELECT id, user_id, type, model, tokens, cost, created_at FROM analysis_records ORDER BY id DESC", conn)
            conn.close()
            st.markdown("### Kullanıcılar")
            st.dataframe(users_df, use_container_width=True)
            st.markdown("### Analiz Kayıtları")
            st.dataframe(records_df, use_container_width=True)
        else:
            st.warning("Bu bölüm sadece admin kullanıcılar içindir.")


if __name__ == "__main__":
    render_dashboard()
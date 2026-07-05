import json
import os
import re
import sqlite3
from io import BytesIO
from typing import Dict, List

import pandas as pd
import requests
import streamlit as st
from PIL import Image
from pypdf import PdfReader
from transformers import pipeline, AutoTokenizer

try:
    import torch
except ImportError:
    torch = None

# Import pricing and auth helpers from modules to keep app.py UI-only
from pricing import MODEL_PRICING, count_tokens, calculate_cost
from auth import init_db, create_user, authenticate_user, add_analysis_record, get_user_records, is_account_locked, record_login_attempt, check_rate_limit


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



def export_records_to_csv(records: List[Dict]) -> str:
    df = pd.DataFrame(records)
    if df.empty:
        df = pd.DataFrame(columns=["type", "model", "tokens", "cost"])
    return df.to_csv(index=False)


def get_client_ip() -> str:
    """Try to determine the client's IP address from environment or query params.

    Note: In many Streamlit deployments the real client IP must be forwarded
    by a reverse proxy using `X-Forwarded-For` or `X-Real-IP`. If you deploy
    behind a proxy, configure it to forward the header and this function
    will pick it up via environment variables or query params.
    """
    # Common reverse-proxy header
    ip = os.environ.get("HTTP_X_FORWARDED_FOR") or os.environ.get("X_REAL_IP") or os.environ.get("REMOTE_ADDR")
    if ip:
        # X-Forwarded-For may contain a comma-separated list
        return ip.split(",")[0].strip()
    # As a fallback try Streamlit query params (if proxy set them)
    try:
        params = st.experimental_get_query_params()
        if "_client_ip" in params:
            return params["_client_ip"][0]
    except Exception:
        pass
    return "unknown"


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
                    client_ip = get_client_ip()
                    user_key = username.strip()
                    ip_key = client_ip
                    # Check both username and IP-based limits. IP-based limits protect
                    # against distributed username probing where the attacker cycles
                    # through many usernames but uses the same IP.
                    if check_rate_limit(user_key, action="login", window_seconds=60, max_calls=8) or check_rate_limit(ip_key, action="login_ip", window_seconds=60, max_calls=20):
                        st.error("Çok fazla giriş denemesi. Lütfen bir süre bekleyin veya eposta doğrulama/reCAPTCHA gerektirin.")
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
                    client_ip = get_client_ip()
                    user_key = username.strip()
                    ip_key = client_ip
                    # Apply both username and IP registration limits
                    if check_rate_limit(user_key, action="register", window_seconds=3600, max_calls=3) or check_rate_limit(ip_key, action="register_ip", window_seconds=3600, max_calls=20):
                        st.error("Çok fazla kayıt denemesi. Lütfen daha sonra deneyin veya eposta doğrulaması gerektirin.")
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
                # Rate-limit analysis requests per user
                if check_rate_limit(st.session_state.user["id"], action="analyze_text", window_seconds=60, max_calls=30):
                    st.error("Çok fazla analiz talebi. Lütfen bekleyin.")
                else:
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
            # Rate-limit heavier RAG operations
            if check_rate_limit(st.session_state.user["id"], action="rag", window_seconds=60, max_calls=5):
                st.error("Çok fazla RAG isteği. Lütfen daha sonra deneyin.")
            else:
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
            # Rate-limit compression per user
            if check_rate_limit(st.session_state.user["id"], action="compress", window_seconds=60, max_calls=20):
                st.error("Çok fazla sıkıştırma talebi. Lütfen bekleyin.")
            else:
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
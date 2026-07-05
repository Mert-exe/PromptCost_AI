# PromptCost AI

PromptCost AI, yapay zeka modellerinin maliyetlerini, token kullanımını ve prompt optimizasyonunu takip etmek için geliştirilmiş bir Streamlit tabanlı araçtır. Metin, görsel, PDF ve API tabanlı kullanım senaryolarında maliyet tahmini yapar.

## Özellikler

- Prompt optimizasyonu ve temizleme
- Model bazlı token ve maliyet hesaplama
- Görsel yükleme ile görsel maliyet tahmini
- RAG simülasyonu ve doküman parçaları üzerinden maliyet analizi
- PDF yükleyerek metin çıkarma ve özetleme
- API maliyet tahmini
- SQLite tabanlı kullanıcı ve analiz geçmişi
- CSV export ve admin panel

## Kurulum

1. Projeyi klonlayın.
2. Sanal ortam oluşturun:
   ```bash
   python -m venv .venv
   ```
3. Sanal ortamı etkinleştirin:
   ```bash
   .\.venv\Scripts\Activate.ps1
   ```
4. Bağımlılıkları kurun:
   ```bash
   pip install -r requirements.txt
   ```
5. Uygulamayı başlatın:
   ```bash
   streamlit run app.py
   ```

## Kullanım

- Giriş yapın veya kayıt olun.
- Hedef modeli ve kullanım senaryosunu seçin.
- İstediğiniz sekmede analiz yapın.
- Her sekmenin altında bulunan “Nasıl kullanılır?” alanından adım adım rehberlik alın.
- Dashboard bölümünden geçmiş kayıtları görüntüleyin ve CSV olarak indirin.

### Özelliklere göre kullanım akışı

- Metin Prompt: Prompt yazın, optimize edin ve token/maliyet tahmini alın.
- Görsel Maliyeti: Görsel yükleyin, detay düzeyini ve maliyeti görün.
- RAG Simülasyonu: Doküman metni veya PDF yükleyin, retrieval benzetimi yapın ve sorgu başına maliyeti hesaplayın.
- Prompt Sıkıştırma: Uzun prompt'u küçültün ve token tasarrufu görün.
- API Maliyeti: Girdi/çıktı token sayısını girin, API maliyetini tahmin edin.
- Dashboard: Geçmiş analizlerinizi görüntüleyin ve dışa aktarın.
- Admin: Yalnızca admin kullanıcılar için kullanıcı ve kayıt yönetim paneli.

## Proje Yapısı

- app.py: Ana Streamlit uygulaması
- tests/test_app.py: Regression ve işlev testleri
- requirements.txt: Bağımlılıklar
- app.db: SQLite veritabanı (ilk çalıştırmada oluşturulur)

## Geliştirme Notları

- Bu proje demo ve geliştirme ortamı için tasarlanmıştır.
- Gerçek üretim ortamı için şifre hashleme, rol tabanlı erişim kontrolü ve güvenli API anahtarı yönetimi eklenmelidir.

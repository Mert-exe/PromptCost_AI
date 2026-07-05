# PromptCost AI

PromptCost AI, yapay zeka modellerinin prompt, token ve maliyet davranışlarını analiz etmek için geliştirilmiş bir Streamlit tabanlı araçtır. Metin, görsel, PDF ve API senaryolarında maliyet tahmini yaparak kullanıcıların daha bilinçli model seçimleri yapmasını sağlar.

## Özellikler

- Prompt optimizasyonu ve temizleme
- Model bazlı token ve maliyet hesaplama
- Görsel yükleme ile görsel maliyet tahmini
- RAG simülasyonu ve doküman parçaları üzerinden maliyet analizi
- PDF yükleyerek metin çıkarma ve özetleme
- API maliyet tahmini
- SQLite tabanlı kullanıcı ve analiz geçmişi
- CSV export ve admin panel
- Her sekme için adım adım kullanım rehberi

## Kurulum

1. Projeyi klonlayın.
2. Sanal ortam oluşturun:
   ```bash
   python -m venv .venv
   ```
3. Sanal ortamı etkinleştirin:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
4. Bağımlılıkları kurun:
   ```bash
   pip install -r requirements.txt
   ```
5. Uygulamayı başlatın:
   ```bash
   # Proje kök dizininde çalıştırın:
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

## Testler

Projeyi doğrulamak için:

```bash
pytest -q
```

## Güvenlik Notları

- Bu proje lokal kullanım ve demo amaçlı tasarlanmıştır.
- Gerçek üretim ortamı için şifre hashleme, rol tabanlı erişim kontrolü ve güvenli API anahtarı yönetimi eklenmelidir.

## Lisans

Bu proje MIT Lisansı ile lisanslanmıştır. Ayrıntılar için [LICENSE](LICENSE) dosyasına bakın.

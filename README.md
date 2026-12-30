# RumenMetan AI v2.4

**Rumen Mikrobiyomu Modülasyonu ve Metan Azaltma Odaklı Akıllı Besleme Optimizasyon Sistemi**

Zooteknistler, veteriner hekimler ve ruminant besleme uzmanları için geliştirilmiş; doğrusal programlama (LP) tabanlı rasyon optimizasyonu, enterik metan tahmini, doğal yem katkısı senaryo analizi, klinik SARA / bolus izleme ve hibrit makine öğrenmesi karar destek platformudur (*Turkcell Yarının Teknoloji Liderleri* — Akıllı Tarım, Gıda ve Biyoteknoloji teması).

## Özellikler

- **5 Görünümlü Koyu Biotech SaaS Arayüzü (`app.py`)**
  1. **Ana Panel:** Yönetici ve klinik özet KPI'ları, 4 model + katkılı senaryo karşılaştırması, Pareto değiş tokuş eğrisi, TMR özeti ve CSV/PDF dışa aktarım.
  2. **Rasyon Optimizasyonu:** `scipy.optimize.linprog` (HiGHS) tabanlı çok amaçlı (`alpha`: maliyet ↔ bazal metan) optimizasyon, dinamik güvenlik payı ve 3 kademeli veteriner skor kartı.
  3. **Doğal Katkılar & Ekonomi:** `TR Ruhsatlı Saha Modu` / `Ar-Ge Simülasyon Modu` ayrımı, Hristov vd. (2025) çoklu katkı kuralı (en fazla 2 farklı ana grup), doz-maliyet ölçekleme ve sürü düzeyi CO₂e / başabaş karbon fiyatı hesabı.
  4. **Mikrobiyom & Canlı Bolus:** 24 saatlik pH/sıcaklık telemetrisi, Plaizier (2008) & Zebeli (2008/2012) klinik SARA ön taraması, `IsolationForest` anomali tespiti ve 4 fonksiyonel grup mekanistik proxy paneli.
  5. **Hibrit ML & Reçete:** Split-conformal %80 tahmin aralıklı `GradientBoostingRegressor` surrogate modeli, OOD (eğitim aralığı) kontrolü, `utf-8-sig` CSV ve ReportLab PDF veteriner reçete çıktısı.

## Klasör Yapısı

```text
.
├── .gitignore
├── .streamlit/
│   └── config.toml            # Koyu Biotech SaaS tema yapılandırması
├── app.py                     # 5 görünümlü Streamlit karar destek arayüzü
├── requirements.txt           # Python bağımlılıkları
├── data/
│   ├── feeds_tr.csv           # Türkiye yerel yem kütüphanesi (10 hammadde × 18 sütun)
│   ├── additives_meta.json    # Katkı meta-analiz katsayıları, doz ve maliyet referansları
│   └── ration_constraints.json# Veteriner/zootekni rasyon kısıtları ve SARA eşikleri
├── docs/
│   └── 01_bilimsel_temel_ve_kaynaklar.md
├── src/
│   ├── __init__.py
│   ├── data_loader.py         # Şema ve fizyolojik tutarlılık doğrulamalı veri yükleyici
│   ├── methane_engine.py      # NASEM/IPCC/Niu metan motoru, katkı ve sürü ekonomisi
│   ├── optimizer.py           # HiGHS LP optimizasyonu ve 3 kademeli skor kartı
│   ├── microbiome_clinical.py # Klinik SARA analizi ve mekanistik mikrobiyom proxy
│   ├── ml_model.py            # Hibrit fizik-bilgili ML modeli ve bolus anomali tespiti
│   └── report_export.py       # UTF-8-SIG CSV ve Türkçe destekli PDF reçete üretimi
└── tests/
    ├── test_faz2_core.py
    ├── test_faz2_ml_microbiome.py
    └── test_faz2_ui_export.py
```

## Bilimsel Temel ve Kaynaklar

- **NASEM (2021):** *Nutrient Requirements of Dairy Cattle* — hayvan besin gereksinimleri (`NEL`, `ME`, `DMI`), `Eq. 14-1a` metan modeli ve `Ca:P` dengesi.
- **Niu vd. (2018):** *Journal of Dairy Science* — süt sığırları için `Eq. 23 EU Animal_C` enterik metan tahmin denklemi (`DMI`, `EE`, `NDF`, süt yağı, canlı ağırlık).
- **IPCC (2019) Tier 2:** Brüt enerji alımı (`GEI`), `Ym` metan dönüşüm faktörleri ve `55.65 MJ/kg CH₄` katsayısı.
- **Plaizier vd. (2008) & Zebeli vd. (2008/2012):** Rumen içi (`pH < 5.6 > 180 dk`, `pH < 5.8 >= 314 dk`) ve retiküler (`pH < 6.0 >= 312 dk`) klinik SARA eşikleri.
- **Katkı Meta-Analizleri:** Kebreab vd. (2025) (*Asparagopsis*), Belanche vd. (2020) (esansiyel yağlar), Ncho vd. (2024) (probiyotik/DFM) ve Hristov vd. (2025) (çoklu katkı alt-toplamsal kuralı).

> **Şeffaflık Notu:** Mikrobiyom modülasyon paneli 16S rRNA / metagenomik laboratuvar ölçümü değil, literatür tabanlı **mekanistik proxy** göstergedir. Hibrit ML modeli ise gerçek GreenFeed/SF₆ çiftlik verileriyle yeniden eğitilmeye hazır **sentetik fizik-bilgili surrogate** modelidir (`gercek_veri_dogrulamasi_yapildi = False`). *Asparagopsis spp.* Türkiye/AB/ABD süt sığırı ruhsatına sahip olmadığından yalnızca **Ar-Ge Simülasyon Modu**nda görüntülenebilir.

## Yerel Kurulum ve Çalıştırma

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Streamlit Cloud Yayın Notu

Depo Streamlit Community Cloud'a bağlandığında ana dosya olarak `app.py` seçilmelidir. Tema ayarları `.streamlit/config.toml`, bağımlılıklar `requirements.txt` üzerinden otomatik yüklenir.

## Testler

```bash
pytest -q
```

# Rumen Mikrobiyomu Modülasyonu ve Metan Azaltma Odaklı Akıllı Besleme Optimizasyon Sistemi

## Faz 1: Bilimsel Temel, Veri Setleri, Katkı Maddesi Meta-Analizi ve Veteriner Rasyon Kısıtları

**Yarışma / Program:** Turkcell Yarının Teknoloji Liderleri (Akıllı Tarım, Gıda ve Biyoteknoloji Teması)  
**Hedef Kullanıcı Kitlesi:** Zooteknistler, veteriner hekimler ve ruminant yem besleme uzmanları  
**Doküman Versiyonu:** 1.2.0  
**Güncelleme Tarihi:** 25 Aralık 2026  

---

## Giriş: Proje Kapsamı ve Metodolojik İlkeler

Bu doküman, geliştirilecek karar destek ve optimizasyon motorunun **Faz 1** bilimsel referans tabanını oluşturmaktadır. Sistem çiftçiler için basitleştirilmiş bir arayüz yerine, doğrudan saha ve çiftlik yönetiminden sorumlu **zooteknistler, veteriner hekimler ve ruminant besleme uzmanlarının** klinik güvenlik, verimlilik ve sera gazı azaltım hedeflerini eş zamanlı yönetebilmesi amacıyla tasarlanmıştır.

### Temel Bilimsel ve Veri Sözleşmesi İlkeleri
1. **Doğrulanabilirlik (Sıfır Tahmin Kuralı):** Bu belgede ve ilişkili veri dosyalarında yer alan tüm enterik metan katsayıları, katkı maddesi doz-yanıt aralıkları, güvenlik sınırları ve besin maddesi içerikleri doğrudan hakemli meta-analizlerden, uluslararası standart kılavuzlardan (IPCC 2019, NASEM 2021, NRC 2001, Feedipedia / INRAE-CIRAD-AFZ) ve tarih damgalı resmi Türkiye piyasa/borsa bültenlerinden alınmıştır.
2. **Açık Birim Standardizasyonu (KM vs. Yaş Yem):** Rasyon hesaplamalarında besin madde içerikleri ve katkı dozajları **kuru madde bazlı** (`% KM`, `Mcal/kg KM`, `mg/kg KM`, `g/kg KM`) olarak; piyasa fiyatları ise sahada satın alma birimi olan **yaş yem bazlı** (`TL/kg yaş yem`) olarak tutulmuştur. Hayvan bazlı doz ve maliyetler `baş/gün` cinsinden etiketlenmiştir.
3. **Faz 2 Veri Dosyaları Sözleşmesi (v1.2.0):**
   - `data/feeds_tr.csv`: 10 Türkiye yem hammaddesi (9 bazal yem + `Kalsiyum Karbonat (Mermer Tozu)`) × 18 sütun (`yem_adi,tur,km_yuzde,hp_yuzde_km,ndf_yuzde_km,adf_yuzde_km,nisasta_yuzde_km,yag_ee_yuzde_km,me_mcal_kg_km,nel_mcal_kg_km,fiyat_tl_kg_yas,ge_mj_kg_km,pef_1_18,pef_8_mm,ca_yuzde_km,p_yuzde_km,kul_yuzde_km,nfc_yuzde_km`).
   - `data/additives_meta.json`: 4 ana doğal katkı grubunun (4. grupta canlı maya ve çok suşlu bakteriyel probiyotikler ayrı alt profiller olarak) dozaj, metan azaltımı (`sut_varsayilan_model_degeri` ve ayrıştırılmış SMD/in vivo alanları), katmanlı veteriner güvenlik eşikleri, maliyet parametreleri (`referans USD/TRY = 51.51`, TCMB 24–25 Aralık 2026), boolean `tr_ruhsatli` + `ruhsat_kapsami` bayrakları ve kök düzeyde `coklu_katki_kurali` (`dogrulama_durumu` dahil).
   - `data/ration_constraints.json`: 650 kg canlı ağırlığa ve 30 L/gün süt verimine sahip multipar Holstein referans inek için NASEM (2021) ve SARA literatürü bazlı sert/yumuşak rasyon optimizasyon kısıtları, `ca_p_orani` (`1.4–2.2`, hedef `1.6`) ve `Kalsiyum Karbonat (Mermer Tozu)` pratik üst sınırı (`0.25 kg KM/gün`).

---

## 1. Enterik Metan Tahmin Denklemleri ve Açık Erişimli Veri Setleri

### 1.1 IPCC (2019) Refinement Tier 2 Enterik Metan Modeli

IPCC 2019 (*2019 Refinement to the 2006 IPCC Guidelines for National Greenhouse Gas Inventories*, Cilt 4, Bölüm 10, Denklem 10.21) uyarınca yıllık enterik metan emisyon faktörü (EF), günlük brüt enerji tüketimi ($\text{GE}$, MJ/baş/gün), metan dönüşüm faktörü ($Y_m$, brüt enerjinin %'si) ve metanın enerji eşdeğeri (`55.65 MJ/kg CH4`) üzerinden hesaplanır:

$$\text{EF}\ (\text{kg CH}_4/\text{baş/yıl}) = \frac{\text{GE} \times \left(\frac{Y_m}{100}\right) \times 365}{55.65}$$

Rasyon optimizasyon motorunda doğrudan kullanılacak **günlük enterik metan** biçimi şöyledir:

$$\text{CH}_4\ (\text{g/baş/gün}) = \frac{\text{GEI}\ (\text{MJ/gün}) \times \left(\frac{Y_m}{100}\right)}{55.65} \times 1000$$

#### IPCC (2019) Tablo 10.12 (Güncellenmiş) — Sığırlar İçin $Y_m$ (%) Aralıkları

2006 kılavuzunda süt sığırları için tek bir varsayılan `%6.5` $Y_m$ değeri kullanılırken, **2019 Refinement** yüksek/orta/düşük süt verimi, sindirilebilir enerji oranı ($\text{DE}$, %) ve rasyon $\text{NDF}$ (%) düzeylerine göre katmanlandırma getirmiştir:

| Hayvan Kategorisi | Rasyon / Verim Özellikleri | Sindirilebilir Enerji ($\text{DE}$, %) | $\text{NDF}$ (% KM) | Güncel $Y_m$ (%) |
| :--- | :--- | :---: | :---: | :---: |
| Süt Sığırı (Yüksek Verimli) | >8,500 kg süt/baş/yıl | $\ge 70\%$ | $\le 35\%$ | **5.7** |
| Süt Sığırı (Yüksek Verimli) | >8,500 kg süt/baş/yıl | $\ge 70\%$ | $> 35\%$ | **6.0** |
| Süt Sığırı (Orta Verimli) | 5,000–8,500 kg süt/baş/yıl | 63–70% | $> 37\%$ | **6.3** |
| Süt Sığırı (Düşük Verimli) | <5,000 kg süt/baş/yıl | $\le 62\%$ | $> 38\%$ | **6.5** |
| Süt Dışı / Kombine Sığır | >%75 düşük kaliteli kaba yem | $\le 62\%$ | — | **7.0** |
| Süt Dışı / Kombine Sığır | >%75 kaliteli kaba yem ve/veya karma rasyon | 62–71% | — | **6.3** |
| Besi (Feedlot — Diğer Tahıllar) | %0–15 kaba yem | $\ge 72\%$ | — | **4.0** |
| Besi (Feedlot — Buhar Ezmeli Mısır + İyonofor) | %0–10 kaba yem | $\ge 75\%$ | — | **3.0** |

*Kaynak: IPCC (2019), Vol. 4, Ch. 10, Eq. 10.21 & Table 10.12 (Updated); Mshary vd. (2024) ve Colombini vd. (2023) ile çapraz doğrulanmıştır.*

---

### 1.2 Empirik Süt Sığırı Enterik Metan Tahmin Denklemleri

#### A. Niu vd. (2018) — GLOBAL NETWORK Kıtalararası ve Avrupa Bölgesel Modelleri

Niu vd. (2018; *Global Change Biology* 24(8):3368–3389, `doi:10.1111/gcb.14094`, `PMC6055644`), 15 ülkeden 154 çalışmaya ait başlangıçta 5,233 kaydı (tam veri seti $n=2,566$: Avrupa 1,423; ABD 1,084; Avustralya 59) kullanarak süt sığırları için en yaygın kabul gören empirik metan denklemlerini geliştirmiştir.

**Birimler:** $\text{CH}_4$ (`g/gün`), $\text{DMI}$ (`kg KM/gün`), $\text{GEI}$ (`MJ/gün`), $\text{NDF}$, $\text{EE}$ (ham yağ), $\text{CP}$ (ham protein), $\text{ash}$ (ham kül) (`% KM`), $\text{MF}$ (süt yağı, `%`), $\text{MP}$ (süt proteini, `%`), $\text{ECM}$ (enerji düzeltilmiş süt, `kg/gün`), $\text{BW}$ (canlı ağırlık, `kg`).

| Kapsam / Tablo | Denklem Kodu | Formül ($\pm$ Standart Hata) | $n$ | RMSPE (%) | CCC |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Kıtalararası (T2) | Eq (1) `GEI_C` | $\text{CH}_4 = [7.13 (\pm 0.581) + 0.0391 (\pm 0.00095) \times \text{GEI}] / 0.05565$ | 3,352 | 17.8 | 0.72 |
| Kıtalararası (T2) | Eq (2) `DMI_C` | $\text{CH}_4 = 124 (\pm 10.44) + 13.3 (\pm 0.32) \times \text{DMI}$ | 3,384 | 17.5 | 0.73 |
| Kıtalararası (T2) | Eq (3) `DMI+NDF_C` | $\text{CH}_4 = 33.2 (\pm 13.54) + 13.6 (\pm 0.33) \times \text{DMI} + 2.43 (\pm 0.245) \times \text{NDF}$ | 3,116 | 17.1 | 0.75 |
| Kıtalararası (T2) | Eq (4) `DMI+EE_C` | $\text{CH}_4 = 163 (\pm 12.9) + 13.3 (\pm 0.35) \times \text{DMI} - 11.0 (\pm 1.39) \times \text{EE}$ | 2,716 | 17.7 | 0.72 |
| Kıtalararası (T2) | Eq (5) `DMI+Com_C` | $\text{CH}_4 = 76.0 (\pm 16.14) + 13.5 (\pm 0.35) \times \text{DMI} - 9.55 (\pm 1.390) \times \text{EE} + 2.24 (\pm 0.268) \times \text{NDF}$ | 2,667 | 17.3 | 0.74 |
| **Kıtalararası (T2)** | **Eq (10) `Animal_C`** *(En iyi kıtalararası)* | $\text{CH}_4 = -60.5 (\pm 17.56) + 12.4 (\pm 0.37) \times \text{DMI} - 8.78 (\pm 1.342) \times \text{EE} + 2.10 (\pm 0.256) \times \text{NDF} + 16.1 (\pm 1.39) \times \text{MF} + 0.148 (\pm 0.0143) \times \text{BW}$ | **2,566** | **16.6** | **0.76** |
| Kıtalararası (T2) | Eq (11) `Animal_no_DMI_C` | $\text{CH}_4 = -37.0 (\pm 22.94) - 12.3 (\pm 1.49) \times \text{EE} + 2.24 (\pm 0.289) \times \text{NDF} + 3.68 (\pm 0.191) \times \text{ECM} + 7.81 (\pm 1.762) \times \text{MF} + 17.7 (\pm 3.78) \times \text{MP} + 0.284 (\pm 0.0148) \times \text{BW}$ | 2,566 | 18.9 | 0.66 |
| Avrupa (T3) | Eq (18) `EU DMI+Com_C` | $\text{CH}_4 = 11.3 (\pm 22.62) + 14.7 (\pm 0.44) \times \text{DMI} + 2.50 (\pm 0.670) \times \text{CP} - 10.8 (\pm 1.49) \times \text{EE} + 3.20 (\pm 0.361) \times \text{NDF} - 2.87 (\pm 1.134) \times \text{ash}$ | 1,467 | 14.7 | 0.71 |
| **Avrupa (T3)** | **Eq (23) `EU Animal_C`** *(TR Holstein için öncelikli)* | $\text{CH}_4 = -52.2 (\pm 21.73) + 13.0 (\pm 0.49) \times \text{DMI} - 10.9 (\pm 1.50) \times \text{EE} + 2.80 (\pm 0.349) \times \text{NDF} + 7.26 (\pm 1.590) \times \text{MF} + 0.154 (\pm 0.0167) \times \text{BW}$ | **1,423** | **14.6** | **0.72** |

**$\text{CH}_4$ Verimi (`g/kg DMI`, Tablo 5) ve $\text{CH}_4$ Yoğunluğu (`g/kg ECM`, Tablo 6):**
- **Eq (38) `Diet_Com_C` (`g/kg DMI`):** $15.4 (\pm 0.76) - 0.354 (\pm 0.0756) \times \text{EE} + 0.173 (\pm 0.0145) \times \text{NDF}$ ($n=2,667$; RMSPE = `%17.0`)
- **Eq (42) `Animal_no_DMI_C` (`g/kg DMI`):** $15.4 (\pm 1.08) - 0.291 (\pm 0.0733) \times \text{EE} + 0.144 (\pm 0.0141) \times \text{NDF} - 0.104 (\pm 0.0094) \times \text{ECM} + 1.34 (\pm 0.087) \times \text{MF} - 1.12 (\pm 0.187) \times \text{MP} + 0.00330 (\pm 0.000729) \times \text{BW}$ ($n=2,566$; RMSPE = `%16.1`)
- **Eq (47) `DMI+Com_C` (`g/kg ECM`):** $13.2 (\pm 0.86) - 0.127 (\pm 0.0207) \times \text{DMI} - 0.393 (\pm 0.0823) \times \text{EE} + 0.114 (\pm 0.0156) \times \text{NDF}$ ($n=2,667$; RMSPE = `%27.2`)

> [!TIP]
> **Türkiye Koşulları İçin Model Seçimi:** Türkiye'deki entansif süt işletmelerinin rasyon profili (mısır silajı + yonca + arpa/mısır + ayçiçeği/soya/pamuk küspesi) Kuzey Amerika'dan ziyade Avrupa rasyonlarına daha yakın olduğundan, bazal metan kestiriminde **Niu vd. (2018) Eq (23) `EU Animal_C`** (RMSPE = `%14.6`) birincil denklem, **Eq (10) `Animal_C`** ise çapraz doğrulama denklemi olarak önerilir.

#### B. NASEM (2021) ve Nielsen vd. (2013) NorFor Denklemleri

- **NASEM (2021), Bölüm 14** (`https://www.ncbi.nlm.nih.gov/books/n/nap25806/pz9-28_1/`; `Mcal/gün` → `g CH4/gün` dönüşümü: $55.65 / 4.184 = 13.30\ \text{Mcal/kg CH}_4$ veya `0.01330 Mcal/g CH4`):
  - **Eq 14-1a (Laktasyondaki İnekler — modifiye Nielsen vd. 2013 / Appuhamy vd. 2016):**
    $$\text{CH}_4\ (\text{Mcal/gün}) = 0.294 (\pm 0.019) \times \text{DMI} - 0.347 (\pm 0.093) \times \text{FA} + 0.0409 (\pm 0.012) \times \text{dNDF}$$
    *(DMI: `kg/gün`; FA [yağ asitleri] ve dNDF [sindirilebilir NDF = `NDF (% KM) × NDF sindirilebilirliği`]: `% KM`; ör. Bölüm 4.3'teki `%35.44` NDF rasyonunda `%50` NDF sindirilebilirliği varsayımı → `dNDF = %17.72 KM`. Not: Düşük yağ asidi [FA] içeriğine sahip bazal rasyonlarda — ör. ~`%1.64` FA — denklem Niu vd. 2018 ve IPCC 2019'a kıyasla ~`%16` daha yüksek CH4 tahmini üretmektedir; bkz. Bölüm 4.3.)*
  - **Eq 14-1b (Düveler — Moraes vd. 2014, $n=414$):**
    $$\text{CH}_4\ (\text{Mcal/gün}) = -0.038 (\pm 0.071) + 0.051 (\pm 0.001) \times \text{GEI} + 0.0091 (\pm 0.0014) \times \text{NDF}$$
  - **Eq 14-1c (Kuru Dönem İnekleri — Moraes vd. 2014, $n=591$):**
    $$\text{CH}_4\ (\text{Mcal/gün}) = 0.69 (\pm 0.048) + 0.053 (\pm 0.001) \times \text{GEI} - 0.045 (\pm 0.012) \times \text{CF}$$
    *(GEI: `Mcal/gün`; NDF ve CF [ham selüloz]: `% KM`.)*
- **Nielsen vd. (2013) NorFor Denklemi:**
  $$\text{CH}_4\ (\text{MJ/gün}) = 1.23 (\pm 0.08) \times \text{DMI} - 0.145 (\pm 0.039) \times \text{FA}_{\text{g/kg KM}} + 0.012 (\pm 0.005) \times \text{NDF}_{\text{g/kg KM}} \quad (R^2 = 0.75,\ \text{RMSE} = 3.10\ \text{MJ/gün})$$

---

### 1.3 Açık Erişimli Ruminant Enterik Metan ve Yem Katkısı Veri Setleri

| # | Veri Seti / Kaynak | Kapsam (Satır × Sütun / Çalışma Sayısı) | İçerik Türü | Lisans | Doğrudan Erişim (DOI / URL) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Global Beef Enteric Methane Mitigation Dataset (1963–2023)** — de Ondarza, Hristov & Tricarico (2024) | **895 satır (muamele) × 138 sütun (değişken)**; 226 hakemli çalışma (21 ülke) | *In vivo* besi sığırı CH4, DMI, rasyon besinleri, katkı maddeleri, sindirilebilirlik, rumen VFA/pH (`Beef Methane Dataset Apr 25 2024 for DiB.xlsx`, 483 KB) | CC BY 4.0 (makale CC BY-NC 4.0) | https://doi.org/10.26207/t749-e840 <br> https://scholarsphere.psu.edu/resources/a4cd8c6e-225c-4e7f-8b8f-b2922ab1aeb3 |
| 2 | **Global Dairy Cow Enteric Methane Mitigation Dataset (1963–2022, v4 Apr 2026)** — de Ondarza, Hristov & Tricarico (2023) | **797 satır (muamele) × 162 sütun (değişken)**; 213 hakemli çalışma (25 ülke) | *In vivo* laktasyonda/kuru süt ineği CH4, CO2, H2, DMI, süt verimi/kompozisyonu, N atılımı, rumen parametreleri (`Dairy Methane Dataset June 5 23 Corrected April 2026.xlsx`) | Open Access / In Copyright (Rights Reserved — akademik atıfla erişilebilir) | https://doi.org/10.26207/hcjx-8w62 <br> https://scholarsphere.psu.edu/resources/aa5f752f-f52c-43ef-a2cf-910853488d61 |
| 3 | **Dietary Essential Oils vs. Monensin in Beef Cattle Meta-Analysis (2026)** — Camargo vd. (UNESP) | **60 *in vivo* çalışma, 181 muamele karşılaştırması** (long-format + blok sayfalı Excel + R kodu, 599.1 kB ZIP) | EO vs. kontrol / EO vs. monensin performans, rumen fermantasyonu, sindirilebilirlik, metan, karaciğer apsesi | CC BY 4.0 | https://doi.org/10.5281/zenodo.23537789 <br> https://zenodo.org/records/23537789 |
| 4 | **Rumen Virome & Methane Emissions in Dairy Cattle (2025)** — Gonzalez Recio vd. | **448 Holstein süt ineği, 8.933 viral OTU (vOTU)** (`ge_virus.fna`, 229.4 MB) | Oxford Nanopore metagenom virom verisi (yüksek/düşük metan yayan inekler, *Methanobrevibacter* arkeofajları) | CC BY 4.0 | https://doi.org/10.5281/zenodo.16968700 <br> https://zenodo.org/records/16968700 |
| 5 | **Clays as Additives in Ruminant Feed: Quantitative Meta-Analysis (2026)** — Hosen vd. | Meta-analiz veri çıkarımı + istatistik kodu (kesin satır/sütun indirme sonrası doğrulanmalı) | Kil katkılarının enterik CH4, sindirim, sağlık ve verime etkisi | Zenodo Açık Erişim | https://zenodo.org/records/22055116 |
| 6 | **Animal Performance & Feed Characteristics for IPCC Tier 2 EF (Bomet, Kenya)** — Ndung'u, Goopy & Kirui (2021) | **131 küçük ölçekli işletme**, 5 dönemli canlı ağırlık ve yem sepeti (ADF, N, GE, DMD) | Ekstansif sistemlerde IPCC Tier 2 aktivite ve emisyon faktörü hesabı | CC BY 4.0 | https://doi.org/10.17632/j5b9d7dd2b.2 <br> https://data.mendeley.com/datasets/j5b9d7dd2b/2 |
| 7 | **Efficacy of 3-NOP & Microbial Taxa in Dairy Cows (2026)** — JDS Ek Materyal | Latin kare denemesi, günlük CH4/H2 diürnal değişimi ve tüm mikrobiyal taksa göreli bolluğu (Excel Table S5) | 3-NOP + çayır silajı/TMR karşılaştırması ve mikrobiyom taksa verileri | Mendeley Data Açık Erişim | https://data.mendeley.com/datasets/5fcg2393mp |
| 8 | **MitiGate Online Meta-Analysis Database (2016)** — Veneman vd. (*Sci. Total Environ.*) | **293 makale, 845 muamele karşılaştırması** (koyun ve sığır metan verimi) | Enterik metan azaltım stratejileri çevrimiçi meta-analiz platformu | Akademik Açık Erişim | https://pubmed.ncbi.nlm.nih.gov/27519318/ |
| 9 | **Kaggle — Farm Emissions and Climate Dataset** *(⚠️ Sentetik Uyarı)* | **10,000+ satır × 20+ sütun** (ayrıca envanter: *Methane Emissions 1990–2018*) | **Sentetik / simülasyon verisidir; bilimsel kalibrasyon için değil, yalnızca yazılım/UI prototipleme testi için kullanılmalıdır.** | Kaggle Açık Lisans | https://www.kaggle.com/datasets/miadul/farm-emissions-and-climate-dataset <br> https://www.kaggle.com/datasets/kkhandekar/methane-emissions-across-the-world-19902018 |

*Ek Teknik Sentez Kaynağı:* Kebreab vd. (2025), *Enteric Methane and Climate Outcomes: Literature Review and Technical Guidance*, NRCS / Technical Advisory Network, `https://doi.org/10.5281/zenodo.15776494`.

*Lisans ve Yeniden Dağıtım Notu:* Global Dairy Cow Enteric Methane Mitigation Dataset (`In Copyright / Rights Reserved`) ve Global Beef Enteric Methane Mitigation Dataset ham veri dosyaları proje deposunda yeniden dağıtılmamaktadır; bu çalışmada yalnızca yayımlanmış hakemli denklemler ve açık erişimli katsayılar akademik atıfla referans alınmıştır.

---

## 2. Doğal Yem Katkı Maddesi Etki Katsayıları ve Veteriner Güvenlik Sınırları

> [!WARNING]
> **Kombine Katkı Kullanım Uyarısı (Sinerji / Antagonizma):** Hristov vd. (2025, *J. Dairy Sci.*) uyarınca birden fazla antimethanogenik yem katkısının aynı rasyonda eş zamanlı kullanımında net metan azalma etkisi, bireysel katkı yüzdelerinin basit toplamına **eşit değildir** (ör. `%40` + `%15` ≠ `%55`). `data/additives_meta.json` kök düzeyindeki `coklu_katki_kurali` bloğunda çarpımsal alt-toplamsal model $R_{\text{toplam}} = 1 - \prod_{i=1}^{k}(1 - r_i)$ ($k \le 2$, aynı anda en fazla 2 farklı ana grup katkısı; ör. CT `%11.0` + EO `%8.8` → `%18.83`) tanımlanmış ve `dogrulama_durumu = "senaryo_varsayimi_deneysel_kombinasyon_dogrulamasi_bekler"` olarak etiketlenmiştir. Ayrıca Türkiye mevzuatına göre ticari filtreleme için her katkı ve alt profilde boolean `tr_ruhsatli` bayrağı (`Asparagopsis`: `false`, diğer 3 grup ve alt profilleri: `true`) yer alır; `tr_ruhsatli: true` katkılarda `ruhsat_kapsami = "kategori_bazli_tr_urun_ve_sus_onayi_gerekli"` olup EFSA QPS / FDA GRAS onayları doğrudan T.C. Tarım ve Orman Bakanlığı ürün ve suş ruhsatı yerine geçmez.

### 2.1 Karşılaştırmalı Meta-Analiz Özet Tablosu (Süt Sığırı Odaklı)

| Katkı Grubu | Önerilen Dozaj | Beklenen $\text{CH}_4$ Azalması (Min / Ort / Maks, %) | DMI / Süt Verimi Etkisi | Rumen pH / SARA Etkisi | Veteriner Güvenlik / Eşik Katmanları | Referans Maliyet (TL/baş/gün, 51.51 TL/USD) |
| :--- | :--- | :---: | :--- | :--- | :--- | :---: |
| **1. Kırmızı Deniz Yosunu (*Asparagopsis* spp.)** | 10–25 mg $\text{CHBr}_3$/kg KM (~%0.2–0.5 OM) | **20.5 / 24.8** *(süt varsayılan)* **– 42.0 / 63.0** *(genel havuz ort. 47.3%)* | DMI **−%6.45**; Süt **−%4.60** (Kebreab 2025) | Tamponlama yok; yüksek $\text{H}_2$ birikimi, SARA izlemi şart | Etkinlik: `10–25` \| Deneysel uyarı: **`30`** \| Plato: `49.81 mg/kg KM` \| Onaylı toksikolojik üst sınır: **`null`** | 38.63–77.27 TL *(uluslararası ön-ticari; TR satışı yok, `tr_ruhsatli: false`)* |
| **2. Kondanse Tanenler (CT)** | 10–30 g CT/kg KM (%1.0–3.0 KM) | **4.0 / 11.0 / 22.0** *(besi ort. %10.9–15.0)* | ≤30 g/kg KM'de nötr; $\text{NH}_3\text{-N}$ −%16, MUN −%9 | pH nötr; şişkinlik (bloat) önler, yem CV düşürür | Konsantre özüt erken uyarı: **`12 g/kg KM`** \| Toplam diyet CT yüksek risk göstergesi: **`55 g CT/kg KM`** *(pratik üst eşik)* | 7.21–87.05 TL *(alt bant: ByProX 14.5 g/gün farkı; üst bant: 30 g/kg KM @ 2.50 USD/kg quebracho özütü)* |
| **3. Esansiyel Yağ Karışımları (EO)** | Standardize: 1.0 g/baş/gün (~44 mg/kg KM, >4 hf); genel: 50–400 mg/kg KM | **5.0 / 8.8 / 12.9** *(Agolin süt; genel Arndt −%5/−%7)* | Süt **+%3.6**, FPCM **+%4.1**, FE **+%4.4**; DMI nötr | pH nötr; plazma haptoglobini −39.67 µg/mL | **`400 mg EO/kg KM`** *(literatür pratik üst eşiği; evrensel toksisite sınırı değil)* | 2.43–4.12 TL *(Agolin ~3.09 TL/baş/gün)* |
| **4a. Canlı Maya (*S. cerevisiae*)** | 1–10 g konsantre/baş/gün ($1\times10^{10}$–$5\times10^{10}$ CFU) | **Doğrudan: 0.0** <br> **Dolaylı yoğunluk: 0 / 3.5 / 5.0** | DMI **+0.44 g/kg CA**; Süt **+1.2 g/kg CA** (+0.78 kg/gün @650 kg) | **Güçlü koruyucu:** pH **+0.03**, laktat **−0.9 mM** | **$1\times10^{11}$ CFU/baş/gün** *(pratik etkinlik platosu; toksisite sınırı değil)* | 1.66–8.30 TL *(TR perakende Rumisacc; Levucell ~4.33 TL)* |
| **4b. Çok Suşlu Bakteriyel Probiyotik (DFM)** | $1\times10^{9}$–$5\times10^{10}$ CFU/baş/gün | **0.0 / 8.5 / 13.0** *(seçilmiş in vivo aralık; SMD dönüşümü değil)* | Genellikle DMI nötr; süt/FCR nötr ila **+%1–3** | *M. elsdenii* ile SARA önleyici; dengesiz LAB riskli | **$1\times10^{11}$ CFU/baş/gün** *(pratik etkinlik platosu; AMR gen negatif suş zorunlu)* | 3.09–7.73 TL *(ticari premiks bandı)* |

---

### 2.2 Grup Bazlı Detaylı Bilimsel Değerlendirme

#### a) Kırmızı Deniz Yosunu (*Asparagopsis taxiformis* / *A. armata* — Bromoform)
- **Mekanizma:** İçerdiği bromoform ($\text{CHBr}_3$), metanojenez yolağının son basamağını katalizleyen metil-koenzim M redüktaz (MCR) enzimindeki kobalt merkezli korrinoid kofaktörü inhibe eder.
- **Meta-Analiz Bulguları:**
  - **Kebreab vd. (2025, *J. Dairy Sci.*, `doi:10.3168/jds.2025-26960`; 14 *in vivo* çalışma, 39 karşılaştırma):** Ortalama `28.3 mg CHBr3/kg KM` dozunda genel (süt+besi havuz) günlük $\text{CH}_4$ **−%47.3**, verim **−%43.3**, yoğunluk **−%39.0**. **Süt sığırı alt grubu ortalaması −%24.8 ± 2.47%** (`~14.7 mg/kg KM`) olup `data/additives_meta.json` içinde **`sut_varsayilan_model_degeri = 24.8`** olarak tanımlanmıştır (süt optimizasyonunda genel havuz `%47.3` yerine bu değer kullanılır). Besi sığırı ortalaması **−%61.2 ± 5.22%** (`~29.2 mg/kg KM`). DMI sütte **−%6.45**, beside **−%3.26**; süt verimi **−%4.60**. Yağ taşıyıcılı formülasyon kurutulmuş biyokütleden daha stabildir.
  - **Purba & Sangsawad (2025, *Vet. Sci.*, `PMC12031153`; 10 makroalg çalışması):** $\text{CH}_4$ verimi **−%51.0** (%95 GA: `%37.0–63.0`; süt `%42.0`, besi `%62.0`; trim-and-fill düzeltilmiş `%44.0`).
  - **Almeida vd. (2021, *Anim. Nutr.*, `PMC8556609`):** $\text{CH}_4$ verimi **−%49.0** (%95 GA: `%30.0–69.0`).
  - **Öncü *in vivo* denemeler:** Kinley vd. (2020) `%0.10–0.20 OM` (~6.6–13.2 mg $\text{CHBr}_3$/kg KM) besi sığırlarında `%40–98` $\text{CH}_4$ düşüşü ve GCAA `+%22–26`; Roque vd. (2019) *A. armata* süt ineklerinde `%0.5 / %1.0 OM` düzeyinde $\text{CH}_4$ veriminde **−%20.5 / −%42.6** ve DMI'da **−%10.8 / −%38.0** düşüş.
- **Veteriner Güvenlik ve Mevzuat:** `veteriner_guvenlik_sinirlari` katmanlı yapıya ayrılmıştır: etkinlik doz aralığı **`10–25 mg CHBr3/kg KM`**, deneysel yüksek doz uyarı eşiği **`30 mg CHBr3/kg KM`**, segmentli meta-analiz azalan marjinal etki platosu **`49.81 mg CHBr3/kg KM`** *(toksikolojik güvenlik sınırı değildir)* ve onaylı toksikolojik üst sınır **`null`** *(Türkiye, AB ve ABD onayı yok; otomatik saha önerisine giremez)*. **Muizelaar vd. (2021, *Foods*, `PMC7998480`)**, sütte (9.1–11 µg/L düşük/orta doz 1. gün; 35 µg/L yüksek doz 9. gün) ve idrarda (10–148 µg/L) bromoform geçişi ile düşük dozda dahi **rumen duvarında enflamasyon ve papilla körelmesi** bildirmiştir (dışkı ve dokularda `<20 µg/kg`). **Stefenoni vd. (2021)** sütte iyot ve bromür artışı saptamıştır (NASEM 2021 maksimum tolere edilebilir rasyon iyot düzeyi: **50 mg/kg KM**). AB (EFSA), ABD (FDA) ve Türkiye'de süt sığırları için ticari ruhsatı bulunmamaktadır (Tricarico vd., 2025).

#### b) Kondanse Tanenler (CT — Proantosiyanidinler)
- **Mekanizma:** Hücre dışı enzim ve proteinlere bağlanarak ruminal protein yıkılımını azaltır, protozoa/metanojenleri baskılar ve H2 üretimini sınırlar.
- **Meta-Analiz Bulguları:**
  - **Purba & Sangsawad (2025, `PMC12031153`):** Fitokimyasal/tanen havuzunda $\text{CH}_4$ verimi **−%13.5** (%95 GA: `%4.0–22.0`; süt **%11.0**, besi **%15.0**; trim-and-fill `%9.0`).
  - **Almeida vd. (2021, `PMC8556609`; %50 tanen):** $\text{CH}_4$ verimi **−%10.0** (%95 GA: `%8.0–14.0`), NDF sindirilebilirliği **−%4.69**.
  - **Orzuna-Orzuna vd. (2021, *Sustainability* 13:7410; 32 besi çalışması, 0.46–60 g/kg KM, ort. 14.6 g/kg KM):** Günlük $\text{CH}_4$ SMD = **−0.474** ($p<0.01$), $\text{CH}_4$/DMI SMD = **−0.408** ($p<0.01$), $\text{NH}_3\text{-N}$ SMD = −0.508, idrar N SMD = −0.338, dışkı N SMD = +0.860, propiyonat SMD = +0.250; konsantre özütte **>12 g/kg KM** *(aktif CT/özüt ayrımı gerekli)* üzerinde DMD, OMD ve NDFD anlamlı biçimde düşmüştür.
  - **Herremans vd. (2020; 58 süt denemesi, ort. 9.5 g/kg KM):** Süt verimi, yağ, protein ve NUE değişmemiş ($p>0.05$); rumen $\text{NH}_3\text{-N}$ **−%16**, MUN **−%9**, idrar N **−%11**, görünür N sindirilebilirliği `%61.51` vs. `%66.17`.
  - **Doğrusal Tahmin Denklemi (Kebreab vd., 2025, `doi:10.5281/zenodo.15776494`):**
    $$\Delta \text{CH}_4\ (\%) = -10.3 - 0.001 \times (\text{Tanen Dozu}_{\text{mg/kg KM}} - 11542)$$
- **Veteriner Güvenlik Eşiği ve Ruhsat:** `12.0 g/kg KM` eşiği **konsantre tanen özütü** için sindirilebilirlik erken uyarısıdır (aktif CT/toplam özüt ayrımı zorunludur). **`55 g CT/kg KM`** *(evrensel toksisite sınırı değil, literatür pratik üst eşiği ve toplam diyet CT yüksek risk göstergesi; Min vd., 2003; Aboagye & Beauchemin, 2019; Kebreab vd. 2025 ve Naumann vd. 2017 uyarı eşiği `>50 g/kg KM`)* üzerinde büzücü tat kaynaklı DMI düşüşü ve protein/lif sindirim baskılanması oluşur. Hidrolize olabilir tanenler (HT, ör. kestane) yüksek dozda hepatotoksisite/nefrotoksisite riski taşırken CT rumenden emilmez. Türkiye'de yüksek özüt maliyeti nedeniyle korunga (*Onobrychis viciifolia*) gibi doğal CT kaynağı kaba yemlerle entegrasyon ekonomik avantaj sunar; sahada yalnızca T.C. Tarım ve Orman Bakanlığı tescilli ticari ürünler kullanılmalıdır.

#### c) Esansiyel Yağ Karışımları (EO)
- **Mekanizma:** Uçucu terpenoid ve fenilpropanoidler lipofilik yapılarıyla Gram-pozitif hidrojen üreticilerini ve metanojenlerle simbiyotik yaşayan protozoaları (özellikle *Isotricha*, *Dasytricha*; toplam protozoa **−%17.4**) baskılar.
- **Meta-Analiz Bulguları:**
  - **Belanche vd. (2020, *Animals* 10(4):620, `PMC7222807`; 23 *in vivo* süt çalışması, *Agolin Ruminant* `1.0 g/baş/gün`, >4 hafta adaptasyon):** Günlük $\text{CH}_4$ **−%8.8**, $\text{CH}_4$ verimi **−%12.9**, $\text{CH}_4$ yoğunluğu (FPCM) **−%9.9**; süt verimi **+%3.6**, FPCM **+%4.1**, yem etkinliği **+%4.4**; DMI ve rumen pH değişmedi.
  - **Arndt vd. (2022, *PNAS*, `PMC12124728`):** Tüm EO çalışmaları ortalaması günlük $\text{CH}_4$ **−%5.0**, verim **−%7.0**.
  - **Orzuna-Orzuna vd. (2022, *Fermentation* 8(6):254; 34 besi çalışması, 5–1200 mg/kg KM):** DMI **+0.209 kg/gün**, GCAA **+0.087 kg/gün**, FE **+0.004 kg/kg**, plazma haptoglobini **−39.67 µg/mL** ($p=0.031$), karbon ayak izi **−%0.83**; ADFD hafif düştü ($p<0.05$).
- **Veteriner Güvenlik Eşiği ve Ruhsat:** **400 mg EO/kg KM**, evrensel toksisite sınırı değil **literatür pratik üst eşiğidir**. Daha yüksek dozlarda (`>400–500 mg/kg KM`; *in vitro* `200 mg/L` kekik yağı / `400 mg/L` karvakrol, Calsamiglia vd., 2007) geniş spektrumlu antimikrobiyal baskılama nedeniyle toplam UYA/selülolitik bakteri inhibisyonu, yem reddi ve süt/et tat değişikliği (özellikle sarımsak yağı; Króliczewska vd., 2023) gelişir. Yüksek kesif yemli besi rasyonlarında karaciğer apsesi riski izlenmelidir (Torres vd., 2021). Standardize olmayan tekli EO'larda mikrobiyota adaptasyonu nedeniyle *in vivo* etkinlik azalabilir (Beauchemin vd., 2022; Lambo vd., 2024). AB/EFSA/FDA kategori bilgileri doğrudan T.C. Tarım ve Orman Bakanlığı ürün ruhsatı yerine geçmez.

#### d) Probiyotikler ve Canlı Maya (*Saccharomyces cerevisiae* + Çok Suşlu Bakteriyel DFM)
- **Canlı Maya (*Saccharomyces cerevisiae*):**
  - **Darabighane vd. (2019, *Ital. J. Anim. Sci.* 18:809–819):** Doğrudan günlük $\text{CH}_4$ ve $\text{CH}_4$/DMI üzerinde **istatistiksel anlamlı etki yoktur ($p>0.05$)**.
  - **Desnoyers vd. (2009, *J. Dairy Sci.* 92:1620–1632, `PMID:19307644`; 110 makale, 157 deneme, 376 muamele):** Rumen pH **+0.03**, toplam VFA **+2.17 mM**, laktik asit eğilimi **−0.9 mM**, OM sindirilebilirliği **+%0.8**, DMI **+0.44 g/kg CA**, süt verimi **+1.2 g/kg CA**, süt yağı eğilimi **+%0.05**.
  - **Poppy vd. (2012, *J. Dairy Sci.* 95:6027–6041):** Maya kültürü süt verimini **+1.18 kg/gün**, FCM'yi **+1.61 kg/gün** artırmıştır.
  - **Actisaf Sc 47 LCA (2024, *Animals* 14:2202) & Darabighane vd. (2026, *Animals* 16:428):** Dolaylı süt karbon ayak izi / $\text{CH}_4$ yoğunluğu **−%2.9 ila −%5.0**; ısı stresinde DMI `+0.30 kg/gün`, süt `+0.75 kg/gün`.
- **Çok Suşlu Bakteriyel Probiyotikler (DFM):**
  - **Ncho vd. (2024, *Animal* 18(6):101180, `PMID:38823282`; 20 sığır çalışması, 49 karşılaştırma):** Tüm probiyotikler havuzunda etki anlamsızken, **çok suşlu bakteriyel probiyotikler alt grubu $\text{CH}_4$'ü anlamlı azaltmıştır (SMD = −0.36, %95 GA: −0.62 ila −0.11, $p=0.005$)**. Redüktif asetojenez + propiyonat üreten kombinasyonlarda **SMD = −0.71** (%95 GA: −1.04 ila −0.36, $p=0.001$). Uzun uygulama süresi $\text{CH}_4$ üretimi ($p=0.001$), verimi ($p=0.032$) ve yoğunluğu ($p=0.012$) düşüşünü güçlendirmektedir.
  - **Sarker vd. (2026, *Transl. Anim. Sci.* 10:txag170, `PMC13730265`):** `additives_meta.json` içindeki **`%0.0–13.0` (ort. `%8.5`)** aralığı Ncho vd. (2024) SMD değerlerinin matematiksel dönüşümü **değildir**; seçilmiş *in vivo* çalışmaların özet aralığıdır: *B. subtilis* (50 g/gün; Jia vd., 2022) $\text{CH}_4$ verimi **−%10.0**, yoğunluğu **−%6.8**; *Propionibacterium* ($5\times10^9$ CFU/gün; Vyas vd., 2014a,b) `%70:30` kaba:kesif rasyonda $\text{CH}_4$/DMI **−%8.0 ila −%13.0** (`%10:90` rasyonda etkisiz).
- **Veteriner Güvenlik ve Ruhsat:** `1×10^11 CFU/baş/gün` değeri toksisite sınırı değil **pratik etkinlik platosudur**. EFSA QPS / FDA GRAS onayı doğrudan T.C. Tarım ve Orman Bakanlığı ürün ve suş ruhsatı yerine geçmez. Bakteriyel DFM suşlarında **antimikrobiyal direnç (AMR) gen taşıyıcılığı negatif** olmalı ve yüksek nişastalı rasyonlarda laktik asit bakterileri *Megasphaera elsdenii* gibi laktat kullanıcı suşlarla dengelenmelidir.

---

## 3. Türkiye Yerel Yem Kütüphanesi Metodolojisi ve Aralık 2026 Piyasa Analizi

Tüm besin madde değerleri `data/feeds_tr.csv` dosyasında **`% KM`** ve **`Mcal/kg KM`** bazında; piyasa fiyatları ise **`TL/kg yaş yem`** bazında sunulmuştur.

### 3.1 Enerji, Nişasta ve Etiket Protein Dönüşüm Metodolojisi
- **Enerji Dönüşümleri:** Feedipedia'da raporlanan ruminant metabolize edilebilir enerjisi ($\text{ME}$, MJ/kg KM) önce `÷ 4.184` ile `Mcal/kg KM` birimine dönüştürülmüş, ardından NASEM (2021, Bölüm 3, Denklem 3-14c) doğrusal katsayısı ile $\text{NEL}_{\text{KM}} = 0.66 \times \text{ME}_{\text{KM}}$ hesaplanmıştır. *(Karşılaştırma amacıyla NRC 2001 $\text{NEL} = 0.703 \times \text{ME} - 0.19$ değerleri Mısır Silajı'nda 1.62, Yonca Kuru Otu'nda 1.22, Mısır Tane'de 2.10 Mcal/kg KM vermektedir.)*
- **Polarimetrik vs. Enzimatik Nişasta:** Baklagil ve yağlı tohum küspelerinde polarimetrik nişasta ölçümü çözünür oligosakkaritlerden (rafinöz, stakiyoz) dolayı yüksek artefakt verdiğinden **Soya Küspesi (%44)** için Feedipedia enzimatik nişasta (`%0.9 KM`, polarimetrik `%6.8` yerine) ve Feedipedia'da nişasta tablosu bulunmayan **Yonca Kuru Otu** (`%0.1 KM`) ile **Ayçiçeği Küspesi (%30)** (`%0.5 KM`) için INRAE-CIRAD-AFZ FeedTables (2018) enzimatik nişasta değerleri kullanılmıştır.
- **Ticari Küspe Protein Etiketleri (Yaş vs. KM):** Türkiye piyasasında `%44 Soya Küspesi` ve `%30 Ayçiçeği Küspesi` isimlendirmeleri **yaş yem bazlı** protein düzeyine işaret eder. Örneğin:
  - Soya Küspesi (`KM %87.7`): `%49.5 HP (KM) × 0.877 = %43.4 HP (yaş yem)`
  - Ayçiçeği Küspesi (`KM %88.9`): `%31.3 HP (KM) × 0.889 = %27.8 HP (yaş yem)`
  - Pamuk Tohumu Küspesi (`KM %90.2`): `%40.0 HP (KM) × 0.902 = %36.1 HP (yaş yem)`
- **Fiziksel Etkililik (`pef_1_18`, `pef_8_mm`) ve Makro Mineraller (`ca_yuzde_km`, `p_yuzde_km`):** `pef_1_18` katsayıları Mertens (1997; 2009 Tablo 5) esas alınarak (mısır silajı `0.90`, yonca kuru otu `0.95`, buğday samanı `1.00`, tane/küspe/kepek `0.40`, mineral `0.00`); `pef_8_mm` katsayıları Penn State Partikül Ayırıcı (PSPS >8 mm; Heinrichs & Jones, 2013/2025), Zebeli vd. (2008, 2012), Ran vd. (2021) ve `PMC7601182` (2020, Tablo 2 buğday samanı `%67.16`) baz alınarak (mısır silajı `0.61`, yonca `0.70`, buğday samanı `0.67`, tüm kesif yemler ve mineral `0.00`) belirlenmiştir. `ca_yuzde_km` ve `p_yuzde_km` değerleri ilgili Feedipedia sayfalarındaki `g/kg KM` ortalamalarının `÷ 10` dönüşümüdür.
- **Ham Kül (`kul_yuzde_km`) ve NFC (`nfc_yuzde_km`):** `kul_yuzde_km` değerleri ilgili Feedipedia sayfalarındaki `Ash % DM` ortalamalarından (`Kalsiyum Karbonat (Mermer Tozu)` için `%99.0` — NASEM 2021 / yemlik CaCO₃) alınmıştır. Lif dışı karbonhidratlar organik yemlerde $\text{NFC} = \max(0, 100 - \text{NDF} - \text{HP} - \text{EE} - \text{Kül})$ formülüyle hesaplanmış; inorganik mineral `Kalsiyum Karbonat (Mermer Tozu)` için `%0.00` olarak sabitlenmiştir.

### 3.2 Yem Hammaddeleri Besin ve Aralık 2026 Fiyat Kaynak Tablosu

| Yem Adı | Tür | Besin Kaynağı (Feedipedia / INRAE) | GE (MJ/kg KM) | ME (MJ → Mcal/kg KM) | NEL (Mcal/kg KM) | pef₁.₁₈ / pef₈ | Ca / P (% KM) | Kül / NFC (% KM) | Yaş Fiyat (TL/kg) | KM Maliyeti (TL/kg KM) | Türkiye Fiyat Kaynağı ve Tarihi |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Mısır Silajı | kaba | Feedipedia `node/12871` *(DM 30–35%)* | 18.8 | 10.8 → 2.58 | 1.70 | 0.90 / 0.61 | 0.19 / 0.17 | 3.7 / 42.30 | **4.53** | 13.94 | Gaziantep TB, Aralık 2026 ay içi üretici ort. (4.50–4.60; Kas. ort. 2.89; USK Eyl. 4.90 TL/kg) |
| Yonca Kuru Otu | kaba | Feedipedia `node/11743` + INRAE enz. niş. | 18.2 | 8.4 → 2.01 | 1.33 | 0.95 / 0.70 | 1.68 / 0.26 | 10.7 / 24.20 | **12.91** | 14.44 | USK ulusal seri, Eylül 2026 (2026 aralığı: 12.24–15.21 TL/kg) |
| Buğday Samanı | kaba | Feedipedia `node/12758` | 18.5 | 6.8 → 1.63 | 1.07 | 1.00 / 0.67 | 0.48 / 0.07 | 6.7 / 10.20 | **4.70** | 5.16 | Samsun TB son tescil, 26 Kasım 2026 (Kas. aralığı 3.80–5.00; USK Eyl. 4.38 TL/kg) |
| Arpa (Tane) | enerji | Feedipedia `node/11705` | 18.4 | 12.4 → 2.96 | 1.96 | 0.40 / 0.00 | 0.08 / 0.39 | 2.6 / 61.90 | **14.37** | 16.50 | TOBB Türkiye borsa ort., 25 Aralık 2026 (Hayvancı.com: 15.55 TL/kg) |
| Mısır (Tane) | enerji | Feedipedia `node/11668` *(yellow)* | 18.8 | 13.6 → 3.25 | 2.15 | 0.40 / 0.00 | 0.02 / 0.32 | 1.5 / 70.90 | **14.09** | 16.42 | TOBB Sarı Mısır borsa ort., 25 Aralık 2026 (Hayvancı.com: 13.04 TL/kg) |
| Soya Küspesi (%44) | protein | Feedipedia `node/11682` *(type 44–46, günc. 30.10.2026)* | 19.5 | 13.2 → 3.15 | 2.08 | 0.40 / 0.00 | 0.39 / 0.71 | 7.4 / 26.40 | **20.50** | 23.38 | Samsun TB ithal (Eyl. 2026: 20.10–22.62) & Mersin %46–47 (410 USD/t × 51.51 = 21.12 TL/kg) bazlı %44 ref. |
| Ayçiçeği Küspesi (%30) | protein | Feedipedia `node/12665` + INRAE `sunflower-meal-oil-5-non-dehulled` | 19.4 | 8.9 → 2.13 | 1.40 | 0.40 / 0.00 | 0.43 / 1.11 | 7.0 / 13.00 | **12.20** | 13.72 | Samsun TB, 11 Aralık 2026 (12.15–12.45; Gaziantep TB 12 aylık: 10.17–12.25 TL/kg) |
| Buğday Kepeği | enerji | Feedipedia `node/12751` | 18.9 | 11.0 → 2.63 | 1.74 | 0.40 / 0.00 | 0.14 / 1.11 | 5.6 / 28.00 | **13.21** | 15.18 | Samsun TB dökme, 22 Aralık 2026 (13.06–13.40; tır bazlı toptan 9.60–11.00 TL/kg) |
| Pamuk Tohumu Küspesi | protein | Feedipedia `node/16275` *(high fibre, low oil)* | 19.9 | 10.2 → 2.44 | 1.61 | 0.40 / 0.00 | 0.29 / 1.22 | 7.1 / 13.20 | **19.50** | 21.62 | TARİŞ %34 protein 25 ton tır bazlı ref. (düşük proteinli %20–24 yerli PTK May. 2026: 9.50–12.00 TL/kg) |
| Kalsiyum Karbonat (Mermer Tozu) | mineral | Feedipedia `node/663` / NASEM (2021) | 0.0 | 0.0 → 0.00 | 0.00 | 0.00 / 0.00 | 38.00 / 0.00 | 99.0 / 0.00 | **2.75** | 2.78 | Hammaddem (Ağu 2026) toptan kalsit 1.50–4.00 TL/kg orta değeri *(dökme: Aspa Yapı 0.85–1.45 TL/kg; 25 kg kargolu perakende: yasinden.com 20.00 TL/kg)* |

*TCMB 24–25 Aralık 2026 gösterge USD/TRY satış kuru: `51.51 TL/USD` (Aralık 2026 ort.: `51.17 TL/USD`).*

Not: Tablodaki ticaret borsası fiyatları toptan tescil bazlı referans değerler olup, optimizasyon arayüzünde kullanıcı tarafından çiftlik teslim fiyatına göre düzenlenebilir.

---

## 4. Yüksek Verimli Süt Sığırı Veteriner Rasyon Kısıtları ve Doğrulama

### 4.1 Referans Hayvan ve NASEM (2021) Gereksinim Hesapları

- **Referans Hayvan:** Holstein-Friesian (Multipar, $\text{Parity} = 1$), **Canlı Ağırlık ($\text{BW}$) = 650 kg** ($\text{BW}^{0.75} = 128.73\ \text{kg}^{0.75}$), **Günlük Süt = 30.0 L/gün** (`30.90 kg/gün`, yoğunluk `1.03 kg/L`), `%3.80` yağ, `%3.20` gerçek protein, `%4.85` laktoz (`ECM = 32.87 kg/gün`, `%4 FCM = 29.97 kg/gün`), `DIM = 100 gün`, `BCS = 3.0`.
- **Yaşama Payı Enerjisi (NASEM 2021, Bölüm 3):**
  $$\text{NEL}_{\text{yaşama payı}} = 0.10 \times 650^{0.75} = 12.87\ \text{Mcal/gün} \quad (\text{NRC 2001: } 0.080 \times 650^{0.75} = 10.30\ \text{Mcal/gün})$$
- **Süt Üretim Enerjisi (NASEM 2021, Bölüm 3):**
  $$\text{NEL}_{\text{süt/kg}} = 9.29(0.038) + 5.85(0.032) + 3.95(0.0485) = 0.7318\ \text{Mcal/kg}$$
  $$\text{NEL}_{\text{süt}} = 0.7318 \times 30.90 = 22.61\ \text{Mcal/gün}$$
- **Toplam Enerji Gereksinimi:**
  $$\text{NEL}_{\text{toplam}} = 12.87 + 22.61 = 35.49\ \text{Mcal/gün}; \quad \text{ME}_{\text{toplam}} = \frac{35.49}{0.66} = 53.77\ \text{Mcal/gün}$$
- **Tahmini Kuru Madde Tüketimi (de Souza vd. 2019 / NASEM 2021):**
  $$\text{DMI} = \big[(3.7 + 5.7\times1) + 0.305(22.61) + 0.022(650) + (-0.689 - 1.87\times1)(3.0)\big] \times \big[1 - (0.212 + 0.136\times1)e^{-0.053\times100}\big] = 22.88\ \text{kg KM/gün}\ (\%3.52\ \text{CA})$$
  *(NRC 2001 karşılaştırma: `22.86 kg KM/gün`.)*

### 4.2 Zorunlu Optimizasyon Kısıtları ve SARA Eşikleri

Tam makine okunabilir tanımlar `data/ration_constraints.json` dosyasındadır:

| Parametre | Min | Hedef Aralık | Maks / Sert Tavan | Birim | Kaynak ve Klinik Gerekçe |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Kuru Madde Tüketimi (DMI) | 20.5 | 22.88 | 24.5 | kg KM/gün | NASEM (2021) Ch. 2 / de Souza vd. (2019) |
| Toplam NDF | 28.0 *(taban 25.0)* | 30.0–35.0 | 38.0 | % KM | NASEM (2021) Tablo 21-1; Mertens (1997) doluluk sınırı |
| Kaba Yem NDF (fNDF) | 19.0 | 21.0–25.0 | 28.0 | % KM | NASEM (2021) Tablo 21-1; tükürük tamponlaması |
| ADF | 17.0 | 19.0–22.0 | 25.0 | % KM | NRC (2001); NASEM (2021) |
| $\text{peNDF}_{>1.18\text{ mm}}$ | 22.0 | **31.2** *(optimal)* | 35.0 | % KM | Mertens (1997): pH ≥ 6.0 ve süt yağı ≥ %3.4; Zebeli vd. (2012) optimum |
| $\text{peNDF}_{>8\text{ mm}}$ | 14.9 | **18.5** *(optimal)* | 22.0 | % KM | Zebeli vd. (2008, 2012); 2021 broken-line eşiği %13.66 |
| Nişasta | 18.0 | 22.0–26.0 | 28.0 *(sert 30.0)* | % KM | NASEM (2021) Tablo 21-1; hızlı fermente arpa için ≤ %26–28 |
| NFC | 32.0 | 36.0–40.0 | 42.0 | % KM | 2021 SARA meta-analizi kırılma noktası: %37.46 |
| Ham Yağ (EE) | 2.5 | 3.0–5.0 | 6.0 *(korunmuş 7.0)* | % KM | NRC (2001); NASEM (2021) Ch. 4; selülolitik bakteri / MFD sınırı |
| Ham Protein (HP) | 16.0 | 16.5–17.0 | 17.5 | % KM | NASEM (2021) Tablo 21-1 (RDP hedefi %10.0 KM) |
| $\text{NEL}$ | 35.49 | 36.0–38.5 | 41.0 | Mcal/gün | NASEM (2021) Ch. 3 & Tablo 21-1 (`1.58–1.80 Mcal/kg KM`) |
| $\text{ME}$ | 53.77 | 54.5–58.5 | 62.0 | Mcal/gün | NASEM (2021) Ch. 3 & Tablo 21-1 (`2.39–2.73 Mcal/kg KM`) |
| Kaba Yem Oranı | 40.0 | 45.0–55.0 | 65.0 | % KM | Rumen sağlığı ve metan/verim dengesi |
| Kalsiyum (Ca) | 0.57 | 0.57–0.64 | 0.64 | % KM | NASEM (2021) Tablo 21-1 |
| Fosfor (P) | 0.35 | 0.35–0.39 | 0.39 | % KM | NASEM (2021) Tablo 21-1 |
| Ca:P Oranı | 1.4 | **1.6** | 2.2 | oran | NASEM (2021) |

**Subakut Rumen Asidozu (SARA) Klinik Tanım Eşikleri:**
- **Plaizier vd. (2008, *Vet. J.* 176:32–43):** Rumen pH `< 5.6` süresinin günde **> 3.0 saat (> 180 dk/gün)** olması.
- **Zebeli vd. (2008, 2012):** Rumen pH `< 5.8` süresinin **≥ 5.24 saat/gün (314 dk/gün)** veya retiküler pH `< 6.0` süresinin **≥ 5.2 saat/gün** olması (günlük ortalama pH `< 6.01` risk sınıflandırması).

**Pratik Hammadde Üst Sınırları:** Buğday Samanı `≤ 2.0 kg KM/gün`, Buğday Kepeği `≤ 3.5 kg KM/gün` (yüksek P:Ca, düşük peNDF), Pamuk Tohumu Küspesi `≤ 2.5 kg KM/gün` (serbest gossipol riski), Arpa `≤ 5.0 kg KM/gün` (hızlı nişasta fermantasyonu), Kalsiyum Karbonat (Mermer Tozu) `≤ 0.25 kg KM/gün` (kalsiyum dengeleme amaçlı; fazlası yem lezzetini ve iz mineral emilimini düşürür). İyot maksimum tolere edilebilir düzey: **50 mg/kg KM** (NASEM 2021).

### 4.3 Örnek Türkiye TMR Rasyonu Fizibilite ve Bazal Metan Doğrulaması

`data/feeds_tr.csv` kullanılarak kurulan örnek dengeli TMR (`DMI = 22.50 kg KM/gün`, `%54.67` kaba yem / `%44.89` kesif yem / `%0.44` mineral):

| Yem Maddesi | Miktar (kg KM/gün) | Miktar (kg Yaş/gün) | Maliyet (TL/kg KM) | Günlük Maliyet (TL/baş) |
| :--- | :---: | :---: | :---: | :---: |
| Mısır Silajı | 7.60 | 23.38 | 13.94 | 105.93 |
| Yonca Kuru Otu | 3.90 | 4.36 | 14.44 | 56.32 |
| Buğday Samanı | 0.80 | 0.88 | 5.16 | 4.13 |
| Arpa (Tane) | 2.40 | 2.76 | 16.50 | 39.60 |
| Mısır (Tane) | 2.70 | 3.15 | 16.42 | 44.34 |
| Soya Küspesi (%44) | 2.80 | 3.19 | 23.38 | 65.45 |
| Ayçiçeği Küspesi (%30) | 0.90 | 1.01 | 13.72 | 12.35 |
| Buğday Kepeği | 0.80 | 0.92 | 15.18 | 12.15 |
| Pamuk Tohumu Küspesi | 0.50 | 0.55 | 21.62 | 10.81 |
| Kalsiyum Karbonat (Mermer Tozu) | 0.10 | 0.10 | 2.78 | 0.28 |
| **TOPLAM** | **22.50** | **40.31** | **15.62** *(ort.)* | **351.35 TL/gün** *(11.71 TL/L süt)* |

- **Rasyon Besin Profili (Kısıt Uyumu):** `HP = %17.07`, `NDF = %35.44`, `ADF = %19.96`, `fNDF = %25.48`, `peNDF>1.18 = %27.58`, `peNDF>8 = %16.41`, `Nişasta = %26.01`, `NFC = %39.05`, `EE = %2.64`, `Kül = %5.80`, `ME = 58.69 Mcal/gün (2.61 Mcal/kg KM)`, `NEL = 38.75 Mcal/gün (1.72 Mcal/kg KM)`, `GEI = 420.71 MJ/gün`, `Ca = %0.63`, `P = %0.38`, `Ca:P = 1.64` — **Ca, P ve Ca:P dahil tüm sert kısıtlar sağlanmaktadır**.
- **Matematiksel LP Fizibilite Doğrulaması (`scipy.optimize.linprog`, HiGHS):** Minimum maliyetli çözüm **`301.30 TL/gün` (`10.04 TL/L süt`)**, `DMI = 20.57 kg KM/gün`, `NEL = 35.49 Mcal/gün`, `Ca = %0.57`, `P = %0.39`, `Ca:P = 1.46` *(Mısır Silajı `8.534`, Buğday Samanı `2.000`, Mısır Tane `4.442`, Soya Küspesi `2.508`, Ayçiçeği Küspesi `2.911`, Kalsiyum Karbonat `0.180 kg KM/gün`)*.
- **Bazal Enterik Metan Tahminlerinin Karşılaştırılması (Katkısız Rasyon):**

| Tahmin Modeli | Günlük $\text{CH}_4$ (g/baş/gün) | $\text{CH}_4$ Verimi (g/kg DMI) | $\text{CH}_4$ Yoğunluğu (g/kg ECM) | Not |
| :--- | :---: | :---: | :---: | :--- |
| IPCC (2019) Tier 2 ($Y_m = 5.7\%$) | 430.9 | 19.2 | 13.1 | NDF ≤ %35 senaryosu |
| IPCC (2019) Tier 2 ($Y_m = 6.0\%$) | 453.6 | 20.2 | 13.8 | NDF > %35 senaryosu (bu rasyon: %35.44) |
| Niu vd. (2018) Eq (2) `DMI_C` | 423.2 | 18.8 | 12.9 | Yalnızca DMI bazlı |
| Niu vd. (2018) Eq (5) `DMI+Com_C` | 434.0 | 19.3 | 13.2 | DMI + NDF + EE |
| Niu vd. (2018) Eq (10) `Animal_C` | 427.2 | 19.0 | 13.0 | En iyi kıtalararası model |
| **Niu vd. (2018) Eq (23) `EU Animal_C`** | **438.5** | **19.5** | **13.3** | **Avrupa / TR öncelikli model** |
| NASEM (2021) Eq 14-1a *(FA ≈ %1.64 KM; %50 NDF sindirilebilirliği varsayımı → dNDF = %17.72 KM)* | 509.1 | 22.6 | 15.5 | Düşük FA nedeniyle yüksek tahmin eğilimi |
| Nielsen vd. (2013) NorFor *(FA ≈ %1.64 KM)* | 531.1 | 23.6 | 16.2 | Düşük FA nedeniyle yüksek tahmin eğilimi |

---

## 5. Akademik Kaynakça ve Piyasa Veri Kaynakları

### Kılavuzlar ve Beslenme Standartları
- IPCC. (2019). *2019 Refinement to the 2006 IPCC Guidelines for National Greenhouse Gas Inventories*, Volume 4: Agriculture, Forestry and Other Land Use, Chapter 10: Emissions from Livestock and Manure Management. https://www.ipcc-nggip.iges.or.jp/wp-content/uploads/2026/03/19R_V4_Ch10_Livestock.pdf
- NASEM (National Academies of Sciences, Engineering, and Medicine). (2021). *Nutrient Requirements of Dairy Cattle* (8th rev. ed.). The National Academies Press. Ch. 3 Energy (`NBK600598`), Ch. 14 Greenhouse Gases (`pz9-28_1`), Ch. 21 Tables (`NBK600587`). https://www.ncbi.nlm.nih.gov/books/NBK600598/
- NRC (National Research Council). (2001). *Nutrient Requirements of Dairy Cattle* (7th rev. ed.). National Academy Press.
- Feedipedia (INRAE-CIRAD-AFZ-FAO). Datasheets: Maize silage (`node/12871`), Alfalfa hay (`node/11743`), Wheat straw (`node/12758`), Barley grain (`node/11705`), Maize grain yellow (`node/11668`), Soybean meal low protein type 44–46 (`node/11682`), Sunflower meal non-dehulled (`node/12665`), Wheat bran (`node/12751`, `node/727`), Cottonseed meal high fibre low oil (`node/16275`). https://www.feedipedia.org/
- INRAE-CIRAD-AFZ FeedTables. (2018). *Sunflower meal, oil < 5%, non dehulled* & *Alfalfa dehydrated*. https://www.feedtables.com/content/sunflower-meal-oil-5-non-dehulled

### Enterik Metan Modelleri ve Açık Veri Setleri
- de Ondarza, M. B., Hristov, A. N., & Tricarico, J. M. (2023). A global dataset of enteric methane mitigation experiments with lactating and non-lactating dairy cows conducted from 1963 to 2022. *Data in Brief*, 49, 109459. https://doi.org/10.26207/hcjx-8w62
- de Ondarza, M. B., Hristov, A. N., & Tricarico, J. M. (2024). Data for "A global dataset of enteric methane mitigation experiments with beef cattle conducted from 1963 to 2023". *Data in Brief*, 55, 110666. https://doi.org/10.26207/t749-e840
- de Souza, R. A., Tempelman, R. J., Allen, M. S., Weiss, W. P., Bernard, J. K., & VandeHaar, M. J. (2019). Predicting nutrient digestibility in high-producing dairy cows / Updating predictions of dry matter intake of lactating dairy cows. *J. Dairy Sci.*, 102, 7948–7960.
- Nielsen, N. I., Volden, H., Åkerlind, M., Brask, M., Hellwing, A. L. F., Storlien, T., & Bertilsson, J. (2013). A prediction equation for enteric methane emission from dairy cows for use in NorFor. *Acta Agric. Scand. A*, 63(3), 126–130.
- Niu, M., Kebreab, E., Hristov, A. N., Oh, J., Arndt, C., Bannink, A., ... & Yu, Z. (2018). Prediction of enteric methane production, yield, and intensity in dairy cattle using an intercontinental database. *Global Change Biology*, 24(8), 3368–3389. https://doi.org/10.1111/gcb.14094 (`PMC6055644`)
- Veneman, J. B., Saetnan, E. R., Clare, A. J., & Newbold, C. J. (2016). MitiGate; an online meta-analysis database for quantification of mitigation strategies for enteric methane emissions. *Science of The Total Environment*, 572, 1166–1174. https://pubmed.ncbi.nlm.nih.gov/27519318/
- Camargo, L. R., et al. (2026). Dietary essential oils versus monensin in beef cattle: meta-analysis dataset and R code. Zenodo. https://doi.org/10.5281/zenodo.23537789
- Gonzalez Recio, O., et al. (2025). The Association of the Rumen Virome with Methane Emissions in Dairy Cattle — vOTUs Database. Zenodo. https://doi.org/10.5281/zenodo.16968700
- Ndung'u, P. W., Goopy, J. P., & Kirui, P. (2021). Animal performance and feed characteristics data used to estimate the IPCC Tier 2 enteric methane emissions for smallholder livestock systems in Bomet, Kenya. Mendeley Data, V2. https://doi.org/10.17632/j5b9d7dd2b.2

### Yem Katkı Maddeleri Meta-Analizleri ve Güvenlik Çalışmaları
- Aboagye, I. A., & Beauchemin, K. A. (2019). Potential of molecular weight and structure of tannins to reduce methane emissions from ruminants: A review. *Animals*, 9(1), 11.
- Almeida, A. K., Hegarty, R. S., & Cowie, A. (2021). Meta-analysis quantifying the potential of dietary additives and rumen modifiers for methane mitigation in ruminant production systems. *Animal Nutrition*, 7(4), 1219–1230. (`PMC8556609`)
- Arndt, C., Hristov, A. N., Price, W. J., McClelland, S. C., Pelaez, A. M., Cueva, S. F., ... & Yu, Z. (2022). Full adoption of the most effective strategies to mitigate methane emissions by ruminants can help meet the 1.5°C target by 2030 but not 2050. *PNAS*, 119(20), e2111294119.
- Belanche, A., Newbold, C. J., Morgavi, D. P., Bach, A., Zweifel, B., & Yáñez-Ruiz, D. R. (2020). A meta-analysis describing the effects of the essential oils blend Agolin Ruminant on performance, rumen fermentation and methane emissions in dairy cows. *Animals*, 10(4), 620. (`PMC7222807`)
- Bowman-Schnug, S. M., et al. (2025). Replacement of monensin with a proprietary tannin-blend additive in calf-fed Holstein steer diets. *Veterinary Sciences*, 12(2), 166. (`PMC11860350`)
- Calsamiglia, S., Busquet, M., Cardozo, P. W., Castillejos, L., & Ferret, A. (2007). Invited review: Essential oils as modifiers of rumen microbial fermentation. *J. Dairy Sci.*, 90(6), 2580–2595.
- Darabighane, B., Salem, A. Z. M., Aghjehgheshlagh, F. M., Mahdavi, A., Zarei, A., Elghandour, M. M. Y., & López, S. (2019). Environmental efficiency of *Saccharomyces cerevisiae* in ruminant diets: a meta-analysis. *Italian Journal of Animal Science*, 18(1), 809–819.
- Darabighane, B., et al. (2026). Live yeast (*Saccharomyces cerevisiae*) under heat stress in dairy cows. *Animals*, 16(3), 428.
- Desnoyers, M., Giger-Reverdin, S., Bertin, G., Duvaux-Ponter, C., & Sauvant, D. (2009). Meta-analysis of the influence of *Saccharomyces cerevisiae* supplementation on ruminal parameters and milk production of ruminants. *J. Dairy Sci.*, 92(4), 1620–1632. https://pubmed.ncbi.nlm.nih.gov/19307644/
- Herremans, S., Vanwindekens, F., Decruyenaere, V., Beckers, Y., & Froidmont, E. (2020). Effect of dietary tannins on milk yield and composition, nitrogen partitioning and nitrogen use efficiency of lactating dairy cows: A meta-analysis. *J. Anim. Physiol. Anim. Nutr.*, 104(5), 1209–1218.
- Hristov, A. N., et al. (2025). Feed additives for methane mitigation: Recommendations for testing. *J. Dairy Sci.*
- Jayanegara, A., Leiber, F., & Kreuzer, M. (2012). Meta-analysis of the relationship between dietary tannin level and methane formation in ruminants from *in vivo* and *in vitro* experiments. *J. Anim. Physiol. Anim. Nutr.*, 96(3), 365–375.
- Kebreab, E., Almeida, K., Ferreira, F., et al. (2025). *Enteric Methane and Climate Outcomes: Literature Review and Technical Guidance*. Zenodo. https://doi.org/10.5281/zenodo.15776494
- Kebreab, E., et al. (2025). Meta-analysis of *Asparagopsis* spp. supplementation in cattle. *J. Dairy Sci.* https://doi.org/10.3168/jds.2025-26960
- Khiaosa-ard, R., & Zebeli, Q. (2013). Meta-analysis of the effects of essential oils and their bioactive compounds on rumen fermentation characteristics and feed efficiency in ruminants. *J. Anim. Sci.*, 91(4), 1819–1830.
- Kinley, R. D., Martinez-Fernandez, G., Matthews, M. K., de Nys, R., Magnusson, M., & Tomkins, N. W. (2020). Mitigating the carbon footprint and improving productivity of ruminant livestock agriculture using a red seaweed. *J. Clean. Prod.*, 259, 120836.
- Min, B. R., Barry, T. N., Attwood, G. T., & McNabb, W. C. (2003). The effect of condensed tannins on the nutrition and health of ruminants fed fresh temperate forages: a review. *Anim. Feed Sci. Technol.*, 106, 3–19.
- Muizelaar, W., Groot, M., van Duinkerken, G., Peters, R., & Dijkstra, J. (2021). Safety and transfer study: Transfer of bromoform present in *Asparagopsis taxiformis* to milk and urine of lactating dairy cows. *Foods*, 10(3), 584. (`PMC7998480`)
- Ncho, C. M., Goel, A., Jeong, C. M., & Choi, Y. H. (2024). Meta-analysis of probiotic supplementation on enteric methane emissions in cattle. *Animal*, 18(6), 101180. https://pubmed.ncbi.nlm.nih.gov/38823282/
- Orzuna-Orzuna, J. F., Dorantes-Iturbide, G., Lara-Bueno, A., Mendoza-Martínez, G. D., Miranda-Romero, L. A., & Hernández-García, P. A. (2021). Effects of dietary tannins' supplementation on growth performance, rumen fermentation, and enteric methane emissions in beef cattle: A meta-analysis. *Sustainability*, 13(13), 7410.
- Orzuna-Orzuna, J. F., et al. (2022). A meta-analysis of essential oils use for beef cattle feed: Rumen fermentation, blood metabolites, meat quality, performance and environmental and economic impact. *Fermentation*, 8(6), 254. https://doi.org/10.3390/fermentation8060254
- Poppy, G. D., Rabiee, A. R., Lean, I. J., Sanchez, W. K., Dorton, K. L., & Morley, P. S. (2012). A meta-analysis of the effects of feeding yeast culture produced by anaerobic fermentation of *Saccharomyces cerevisiae* on milk production of lactating dairy cows. *J. Dairy Sci.*, 95(10), 6027–6041.
- Purba, R. A. P., & Sangsawad, P. (2025). Systematic review and meta-analysis of macroalgae and phytochemicals for enteric methane mitigation in cattle. *Veterinary Sciences*. (`PMC12031153`)
- Roque, B. M., Salwen, J. K., Kinley, R., & Kebreab, E. (2019). Inclusion of *Asparagopsis armata* in lactating dairy cows' diet reduces enteric methane emission by over 50 percent. *J. Clean. Prod.*, 234, 132–138.
- Roque, B. M., Venegas, M., Kinley, R. D., de Nys, R., Duarte, T. L., Yang, X., & Kebreab, E. (2021). Red seaweed (*Asparagopsis taxiformis*) supplementation reduces enteric methane by over 80 percent in beef steers. *PLoS ONE*, 16(3), e0247820. (`PMC7968649`)
- Sarker, M. B., et al. (2026). Bacterial direct-fed microbials and enteric methane mitigation in ruminants. *Transl. Anim. Sci.*, 10, txag170. (`PMC13730265`)
- Stefenoni, H. A., et al. (2021). Effects of the macroalga *Asparagopsis taxiformis* and oregano leaves on methane emission, rumen fermentation, and lactational performance of dairy cows. *J. Dairy Sci.*, 104(4), 4157–4173.

### Rumen Sağlığı, peNDF ve SARA
- Mertens, D. R. (1997). Creating a system for meeting the fiber requirements of dairy cows. *J. Dairy Sci.*, 80(7), 1463–1481.
- Mertens, D. R. (2009). Maximizing forage use by dairy cows. *WCDS Advances in Dairy Technology*, 21, 303–319 (Table 5 compiled from Mertens 1997).
- Heinrichs, A. J., & Jones, C. M. (2013/2025). *Penn State Particle Separator (PSPS) Guidelines*. Penn State Extension.
- Ran, T., Saleem, A. M., Shen, Y., Ribeiro, G. O., Beauchemin, K. A., & Yang, W. (2021). Effects of physically effective NDF on rumen fermentation and performance. *J. Anim. Sci.*, 99(2), skab011.
- Rivera-Chacon, R., & Zebeli, Q. (2022). Physically effective fiber and rumen health in cattle. (`PMC9105827`)
- Wheat straw PSPS particle distribution reference (2020). (`PMC7601182`, Table 2: >8 mm retention 67.16%).
- Plaizier, J. C., Krause, D. O., Gozho, G. N., & McBride, B. W. (2008). Subacute ruminal acidosis in dairy cows: The physiological causes, incidence and consequences. *The Veterinary Journal*, 176(1), 32–43.
- Zebeli, Q., Dijkstra, J., Tafaj, M., Steingass, H., Ametaj, B. N., & Drochner, W. (2008). Modeling the adequacy of dietary fiber in dairy cows based on the responses of ruminal pH and milk fat production to composition of the diet. *J. Dairy Sci.*, 91(5), 2046–2056.
- Zebeli, Q., Aschenbach, J. R., Tafaj, M., Boguhn, J., Ametaj, B. N., & Drochner, W. (2012). Invited review: Role of physically effective fiber and estimation of dietary fiber adequacy in high-producing dairy cattle. *J. Dairy Sci.*, 95(3), 1041–1056.
- Meta-Analysis (2021). Models to predict the risk of subacute ruminal acidosis in dairy cows based on dietary and cow factors. *J. Dairy Sci.*, 104(7).

### Türkiye Yem Piyasa Fiyat Kaynakları (Aralık 2026)
- Gaziantep Ticaret Borsası (GTB), Aylık Bülten & Tescil Fiyatları (Eylül–Aralık 2026). https://www.gtb.org.tr/aylik-bulten
- Samsun Ticaret Borsası (STB), Piyasa Verileri (Buğday Samanı 26.11.2026, Ayçiçeği Küspesi 11.12.2026, Buğday Kepeği 22.12.2026, Soya Küspesi İthal Eyl. 2026). https://www.samsuntb.org.tr/piyasa-verileri/
- Ulusal Süt Konseyi (USK) & Kaba Yem Fiyat Takibi (Eylül–Aralık 2026). https://www.maralfalfa.com.tr/kaba-yem-fiyatlari/
- Türkiye Cumhuriyet Merkez Bankası (TCMB) Gösterge Döviz Kurları (24–25 Aralık 2026: `51.51 TL/USD`). https://yatirimci.ai/doviz-kurlari/abd-dolari-usd/gecmis-kurlar/2026/aralik
- Ayçiçeği Küspesi, Arpa ve Mısır piyasa göstergeleri (23–25 Aralık 2026). https://hayvanci.com/fiyatlar/aycicegi-kuspesi
- Trendyol / İntegro Pakmaya Rumisacc 25 kg Canlı Maya Perakende Fiyatı (Aralık 2026: `166 TL/kg`). https://www.trendyol.com/genel-markalar/pakmaya-rumisacc-saccharomyces-canli-maya-ruminant-hayvan-tamamlayici-yemi-25-kg-p-794581759
- IndexBox (2026). *Quebracho Tannin Extract Market Report* (11 Aralık 2026: toptan teslim 2.50–6.00 USD/kg).
- *RSC Green Chemistry* (2026), 28:6284 (Endüstriyel kabuk tanen özütü asgari satış fiyatı: 2.1 EUR/kg).
- Hammaddem (Ağustos 2026). *Kalsit Fiyatları 2026 — Kalsit Tozu Ton Fiyatı* (`1.500–4.000 TL/ton`, orta değer `2.75 TL/kg`). https://hammaddem.co/malzeme/kalsit
- Aspa Yapı (Ağustos 2026). *Mermer Tozu Ton Fiyatları* (dökme: `850–1.450 TL/ton`). https://www.aspayapi.com/mermer-tozu/
- Çelik Mikrobesin / yasinden.com (2026). *Yemlik Mermer Tozu 25 Kg* (`500 TL`, ücretsiz kargolu perakende `20.00 TL/kg`). https://yasinden.com/urun/mermer-tozu

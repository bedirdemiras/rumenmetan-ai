"""Mechanistic rumen microbiome modulation proxy and clinical bolus SARA panel (Step 2.2)."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .data_loader import load_constraints

VALID_SENSOR_LOCATIONS: frozenset[str] = frozenset({"rumen", "retikuler"})
VALID_BOLUS_SCENARIOS: frozenset[str] = frozenset(
    {"saglikli", "sinirda_sara", "siddetli_sara", "isi_stresi"}
)

SCIENTIFIC_DISCLAIMER = (
    "Bu panel 16S rRNA veya metagenomik laboratuvar ölçümü değildir; "
    "rasyon kimyası, katkı mekanizmaları ve bolus pH verisinden türetilen "
    "literatür bazlı mekanistik proxy göstergeleridir."
)


def _clamp(value: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, value)))


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} sayısal olmalıdır, verilen: {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} sonlu bir sayı olmalıdır (NaN/Inf yasak), verilen: {value!r}")
    return fval


def _validate_series(
    series: Sequence[float] | np.ndarray,
    name: str,
    min_val: float,
    max_val: float,
) -> np.ndarray:
    if series is None or isinstance(series, (str, bytes, Mapping)):
        raise ValueError(f"{name} tek boyutlu sayısal bir seri olmalıdır.")
    try:
        items = list(series)
    except TypeError as exc:
        raise ValueError(f"{name} yinelenebilir (iterable) sayısal bir seri olmalıdır.") from exc
    if len(items) == 0:
        raise ValueError(f"{name} boş olamaz.")

    arr = np.empty(len(items), dtype=float)
    for idx, val in enumerate(items):
        if isinstance(val, (bool, np.bool_)) or not isinstance(
            val, (int, float, np.integer, np.floating)
        ):
            raise ValueError(
                f"{name}[{idx}] sayısal olmalıdır (bool/metin/None yasak), verilen: {val!r}"
            )
        fval = float(val)
        if not math.isfinite(fval):
            raise ValueError(
                f"{name}[{idx}] sonlu olmayan değer içeriyor (NaN/Inf yasak): {val!r}"
            )
        if not (min_val <= fval <= max_val):
            raise ValueError(
                f"{name}[{idx}] fizyolojik aralık [{min_val}, {max_val}] dışında: {fval}"
            )
        arr[idx] = fval
    return arr


def _extract_sara_thresholds(constraints: Mapping[str, Any] | None) -> dict[str, float]:
    payload = constraints if constraints is not None else load_constraints()
    sara = payload.get("sara_asidoz_klinik_esikleri")
    if not isinstance(sara, Mapping):
        raise ValueError("constraints içinde 'sara_asidoz_klinik_esikleri' bloğu bulunamadı.")

    plaizier = sara["plaizier_2008"]
    zebeli = sara["zebeli_2008_2012"]
    retikuler_sure_saat = float(zebeli.get("retikuler_sure_saat_esigi", 5.2))
    return {
        "plaizier_ph": _require_finite_float(plaizier["rumen_ph_esigi"], "plaizier_2008.rumen_ph_esigi"),
        "plaizier_dk": _require_finite_float(
            plaizier["gunluk_sure_dakika_esigi"], "plaizier_2008.gunluk_sure_dakika_esigi"
        ),
        "zebeli_rumen_ph": _require_finite_float(
            zebeli["rumen_ph_esigi"], "zebeli_2008_2012.rumen_ph_esigi"
        ),
        "zebeli_rumen_dk": _require_finite_float(
            zebeli["gunluk_sure_dakika_esigi"], "zebeli_2008_2012.gunluk_sure_dakika_esigi"
        ),
        "zebeli_retikuler_ph": _require_finite_float(
            zebeli.get("retikuler_ph_esigi", 6.0), "zebeli_2008_2012.retikuler_ph_esigi"
        ),
        "zebeli_retikuler_dk": _require_finite_float(
            retikuler_sure_saat * 60.0, "zebeli_2008_2012.retikuler_sure_saat_esigi"
        ),
        "ortalama_ph_min": _require_finite_float(
            sara["ortalama_gunluk_rumen_ph_min"], "ortalama_gunluk_rumen_ph_min"
        ),
    }


def evaluate_bolus_sara_risk(
    ph_series: Sequence[float] | np.ndarray,
    temp_series: Sequence[float] | np.ndarray | None = None,
    sample_interval_minutes: float = 10.0,
    sensor_location: str = "retikuler",
    constraints: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate clinical SARA and heat-stress/fever risk from bolus pH/temperature telemetry."""
    if sensor_location not in VALID_SENSOR_LOCATIONS:
        raise ValueError(
            f"Geçersiz sensor_location '{sensor_location}'. "
            f"İzin verilenler: {sorted(VALID_SENSOR_LOCATIONS)}"
        )

    interval_min = _require_finite_float(sample_interval_minutes, "sample_interval_minutes")
    if interval_min <= 0.0 or interval_min > 60.0:
        raise ValueError(
            "sample_interval_minutes (0.0, 60.0] dakika aralığında olmalıdır, "
            f"verilen: {interval_min}"
        )

    ph_arr = _validate_series(ph_series, "ph_series", 3.5, 8.5)
    if len(ph_arr) < 6:
        raise ValueError(
            f"SARA risk değerlendirmesi için en az 6 ölçüm gereklidir, verilen: {len(ph_arr)}"
        )
    temp_arr: np.ndarray | None = None
    if temp_series is not None:
        temp_arr = _validate_series(temp_series, "temp_series", 20.0, 45.0)
        if len(temp_arr) != len(ph_arr):
            raise ValueError(
                f"temp_series uzunluğu ({len(temp_arr)}) ph_series uzunluğu ({len(ph_arr)}) ile "
                "eşleşmiyor."
            )

    thresholds = _extract_sara_thresholds(constraints)
    gozlem_suresi_saat = float(len(ph_arr) * interval_min / 60.0)

    ph_mean = float(np.mean(ph_arr))
    ph_min = float(np.min(ph_arr))
    ph_max = float(np.max(ph_arr))
    ph_5_6_alti_dk = float(np.sum(ph_arr < thresholds["plaizier_ph"]) * interval_min)
    ph_5_8_alti_dk = float(np.sum(ph_arr < thresholds["zebeli_rumen_ph"]) * interval_min)
    ph_6_0_alti_dk = float(np.sum(ph_arr < thresholds["zebeli_retikuler_ph"]) * interval_min)

    uyarilar: list[str] = []
    klinik_aksiyon_onerileri: list[str] = []

    plaizier_uygulanabilir = sensor_location == "rumen"
    if sensor_location == "rumen":
        plaizier_tetiklendi = ph_5_6_alti_dk > thresholds["plaizier_dk"]
        zebeli_tetiklendi = ph_5_8_alti_dk >= thresholds["zebeli_rumen_dk"]
        orta_sure_tetik = ph_5_8_alti_dk >= 180.0
    else:
        plaizier_tetiklendi = False
        zebeli_tetiklendi = ph_6_0_alti_dk >= thresholds["zebeli_retikuler_dk"]
        orta_sure_tetik = ph_6_0_alti_dk >= 180.0
        uyarilar.append(
            "Retiküler bolus pH değerleri rumenden ortalama ~0.2 birim daha yüksektir; "
            "Plaizier (2008) rumen eşiği doğrudan uygulanmayıp Zebeli (2012) retiküler eşiği "
            f"(pH < {thresholds['zebeli_retikuler_ph']:.1f}, ≥{thresholds['zebeli_retikuler_dk']:.0f} dk) esas alınmıştır."
        )

    if gozlem_suresi_saat < 20.0:
        uyarilar.append(
            f"Gözlem süresi {gozlem_suresi_saat:.2f} saat (< 20.0 saat); süreler 24 saate "
            "otomatik ekstrapole edilmemiştir. Kesin klinik SARA değerlendirmesi için tam gün "
            "(24 saat) kayıt gereklidir."
        )

    sicaklik_istatistikleri: dict[str, Any] | None = None
    isi_stresi_uyarisi = False
    if temp_arr is not None:
        drinking_mask = temp_arr < 36.0
        su_icme_ornek_sayisi = int(np.sum(drinking_mask))
        su_icme_olayi_sayisi = int(
            np.sum(drinking_mask & ~np.concatenate(([False], drinking_mask[:-1])))
        )
        phys_mask = ~drinking_mask
        phys_vals = temp_arr[phys_mask] if np.any(phys_mask) else temp_arr
        ortalama_fizyolojik_c = float(np.mean(phys_vals))
        min_c = float(np.min(temp_arr))
        maks_c = float(np.max(temp_arr))
        isi_stresi_uyarisi = (ortalama_fizyolojik_c > 39.8) or (maks_c >= 40.5)
        sicaklik_istatistikleri = {
            "ortalama_fizyolojik_c": ortalama_fizyolojik_c,
            "min_c": min_c,
            "maks_c": maks_c,
            "su_icme_olayi_sayisi": su_icme_olayi_sayisi,
            "su_icme_ornek_sayisi": su_icme_ornek_sayisi,
            "isi_stresi_veya_ates_uyarisi": isi_stresi_uyarisi,
        }
        if isi_stresi_uyarisi:
            uyarilar.append(
                f"Isı stresi veya ateş şüphesi: fizyolojik ortalama sıcaklık "
                f"{ortalama_fizyolojik_c:.2f} °C (>39.8 °C) veya maksimum sıcaklık "
                f"{maks_c:.2f} °C (≥40.5 °C)."
            )

    if plaizier_tetiklendi or zebeli_tetiklendi:
        risk_seviyesi = "YUKSEK_SARA"
        klinik_aksiyon_onerileri.extend(
            [
                "Acil veteriner değerlendirmesi yapın; nişasta/NFC yükünü ve hızlı fermente olan arpa oranını düşürün.",
                "TMR partikül dağılımını (PSPS elekleri) ve yem seçme (sorting) davranışını kontrol edin; peNDF>8 ve kaba yem uzunluğunu artırın.",
                "Tamponlayıcı (sodyum bikarbonat vb.) ve canlı maya (Saccharomyces cerevisiae) desteğini veteriner protokolüyle değerlendirin.",
            ]
        )
    elif ph_mean < thresholds["ortalama_ph_min"] or orta_sure_tetik:
        risk_seviyesi = "ORTA"
        klinik_aksiyon_onerileri.extend(
            [
                "Önleyici izlem başlatın; TMR karıştırma homojenliğini ve yemlikteki kalan yem oranını kontrol edin.",
                "Nişasta-peNDF dengesini gözden geçirin ve gerekirse kaba yem/canlı maya desteği ekleyin.",
            ]
        )
    else:
        risk_seviyesi = "DUSUK"
        klinik_aksiyon_onerileri.append(
            "Rumen/retiküler pH profili fizyolojik aralıkta; mevcut TMR yönetimini ve düzenli bolus takibini sürdürün."
        )

    if isi_stresi_uyarisi:
        klinik_aksiyon_onerileri.append(
            "Soğutma (fan/duş), temiz serin su erişimi ve ateş/enfeksiyon ayırıcı muayenesi uygulayın."
        )
    if gozlem_suresi_saat < 20.0:
        klinik_aksiyon_onerileri.append(
            "Klinik eşik kararını kesinleştirmek için en az 24 saatlik kesintisiz bolus kaydı toplayın."
        )

    return {
        "sensor_location": sensor_location,
        "orneklem_araligi_dk": interval_min,
        "gozlem_suresi_saat": gozlem_suresi_saat,
        "risk_seviyesi": risk_seviyesi,
        "plaizier_2008_uygulanabilir": plaizier_uygulanabilir,
        "plaizier_2008_tetiklendi": plaizier_tetiklendi,
        "zebeli_2008_2012_tetiklendi": zebeli_tetiklendi,
        "ph_istatistikleri": {
            "ortalama": ph_mean,
            "min": ph_min,
            "maks": ph_max,
            "ph_5_6_alti_dk": ph_5_6_alti_dk,
            "ph_5_8_alti_dk": ph_5_8_alti_dk,
            "ph_6_0_alti_dk": ph_6_0_alti_dk,
        },
        "sicaklik_istatistikleri": sicaklik_istatistikleri,
        "uyarilar": uyarilar,
        "klinik_aksiyon_onerileri": klinik_aksiyon_onerileri,
    }


def _apply_drinking_bouts(
    temp_arr: np.ndarray,
    t_hr: np.ndarray,
    bout_hours: Sequence[float],
    interval_min: float,
    rng: np.random.Generator,
    low_range: tuple[float, float],
) -> None:
    bout_width_hr = max(interval_min / 60.0 * 1.1, 0.17)
    for center_hr in bout_hours:
        idx = np.where((t_hr >= center_hr) & (t_hr < center_hr + bout_width_hr))[0]
        if len(idx) == 0:
            nearest = int(np.argmin(np.abs(t_hr - center_hr)))
            idx = np.array([nearest])
        for i in idx:
            temp_arr[i] = float(rng.uniform(low_range[0], low_range[1]))


def generate_synthetic_bolus_day(
    scenario: str = "saglikli",
    seed: int = 42,
    sample_interval_minutes: float = 10.0,
) -> dict[str, Any]:
    """Generate deterministic 24-hour synthetic bolus pH and temperature telemetry for demos."""
    if scenario not in VALID_BOLUS_SCENARIOS:
        raise ValueError(
            f"Geçersiz senaryo '{scenario}'. İzin verilenler: {sorted(VALID_BOLUS_SCENARIOS)}"
        )
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed tam sayı (int) olmalıdır, verilen: {seed!r}")
    interval_min = _require_finite_float(sample_interval_minutes, "sample_interval_minutes")
    if not (0.0 < interval_min <= 1440.0):
        raise ValueError(
            f"sample_interval_minutes (0, 1440] aralığında olmalıdır, verilen: {interval_min}"
        )

    n_points = max(1, int(round(1440.0 / interval_min)))
    zaman_dk = [float(i * interval_min) for i in range(n_points)]
    t_hr = np.asarray(zaman_dk, dtype=float) / 60.0
    rng = np.random.default_rng(seed)

    if scenario == "saglikli":
        ph_arr = 6.42 + 0.15 * np.sin(2.0 * np.pi * (t_hr - 2.0) / 12.0) + rng.normal(
            0.0, 0.04, n_points
        )
        ph_arr = np.clip(ph_arr, 6.12, 6.78)
        temp_arr = 38.90 + 0.14 * np.sin(2.0 * np.pi * (t_hr - 10.0) / 24.0) + rng.normal(
            0.0, 0.05, n_points
        )
        temp_arr = np.clip(temp_arr, 38.40, 39.40)
        _apply_drinking_bouts(temp_arr, t_hr, (3.5, 9.0, 14.5, 20.0), interval_min, rng, (33.2, 34.8))

    elif scenario == "sinirda_sara":
        ph_arr = 6.26 + 0.08 * np.sin(2.0 * np.pi * t_hr / 12.0) + rng.normal(
            0.0, 0.04, n_points
        )
        ph_arr = np.clip(ph_arr, 6.06, 6.48)
        dip_mask = ((t_hr >= 6.0) & (t_hr < 7.9)) | ((t_hr >= 18.0) & (t_hr < 19.9))
        ph_arr[dip_mask] = np.clip(
            5.74 + rng.normal(0.0, 0.025, int(np.sum(dip_mask))), 5.66, 5.79
        )
        temp_arr = 39.08 + 0.14 * np.sin(2.0 * np.pi * (t_hr - 10.0) / 24.0) + rng.normal(
            0.0, 0.05, n_points
        )
        temp_arr = np.clip(temp_arr, 38.60, 39.55)
        _apply_drinking_bouts(temp_arr, t_hr, (4.0, 11.5, 19.0), interval_min, rng, (33.4, 34.9))

    elif scenario == "siddetli_sara":
        ph_arr = 6.14 + 0.07 * np.sin(2.0 * np.pi * t_hr / 12.0) + rng.normal(
            0.0, 0.04, n_points
        )
        ph_arr = np.clip(ph_arr, 6.02, 6.38)
        severe_mask = ((t_hr >= 5.0) & (t_hr < 7.3)) | ((t_hr >= 17.0) & (t_hr < 19.3))
        mod_mask = ((t_hr >= 7.3) & (t_hr < 9.1)) | ((t_hr >= 19.3) & (t_hr < 21.1))
        mild_mask = ((t_hr >= 9.1) & (t_hr < 10.6)) | ((t_hr >= 21.1) & (t_hr < 22.6))
        ph_arr[severe_mask] = np.clip(
            5.44 + rng.normal(0.0, 0.06, int(np.sum(severe_mask))), 5.20, 5.57
        )
        ph_arr[mod_mask] = np.clip(
            5.70 + rng.normal(0.0, 0.035, int(np.sum(mod_mask))), 5.61, 5.78
        )
        ph_arr[mild_mask] = np.clip(
            5.89 + rng.normal(0.0, 0.035, int(np.sum(mild_mask))), 5.81, 5.97
        )
        temp_arr = 39.25 + 0.16 * np.sin(2.0 * np.pi * (t_hr - 10.0) / 24.0) + rng.normal(
            0.0, 0.06, n_points
        )
        temp_arr = np.clip(temp_arr, 38.70, 39.75)
        _apply_drinking_bouts(temp_arr, t_hr, (5.5, 13.0, 20.5), interval_min, rng, (33.0, 34.7))

    else:  # isi_stresi
        ph_arr = 6.17 + 0.08 * np.sin(2.0 * np.pi * (t_hr - 1.0) / 12.0) + rng.normal(
            0.0, 0.035, n_points
        )
        ph_arr = np.clip(ph_arr, 6.02, 6.36)
        temp_arr = 40.15 + 0.18 * np.sin(2.0 * np.pi * (t_hr - 9.0) / 24.0) + rng.normal(
            0.0, 0.05, n_points
        )
        peak_mask = (t_hr >= 13.0) & (t_hr < 16.0)
        temp_arr[peak_mask] = temp_arr[peak_mask] + 0.42
        temp_arr = np.clip(temp_arr, 39.65, 41.20)
        _apply_drinking_bouts(
            temp_arr, t_hr, (2.5, 7.0, 11.5, 16.5, 21.0), interval_min, rng, (32.5, 34.8)
        )

    return {
        "veri_kaynagi": "sentetik_demo_telemetri",
        "senaryo": scenario,
        "seed": seed,
        "orneklem_araligi_dk": interval_min,
        "zaman_dk": zaman_dk,
        "ph_serisi": [round(float(v), 4) for v in ph_arr],
        "sicaklik_c_serisi": [round(float(v), 3) for v in temp_arr],
    }


def _extract_active_additives(
    additive_result: Mapping[str, Any] | None,
) -> tuple[set[str], dict[str, Mapping[str, Any]], float | None]:
    if additive_result is None:
        return set(), {}, None
    if not isinstance(additive_result, Mapping):
        raise ValueError("additive_result sözlük (mapping) veya None olmalıdır.")

    raw_ch4 = additive_result.get("net_ch4_azalma_pct")
    if raw_ch4 is None:
        net_ch4_pct: float | None = None
    else:
        net_ch4_pct = _require_finite_float(raw_ch4, "additive_result.net_ch4_azalma_pct")

    active_ids: set[str] = set()
    details_by_id: dict[str, Mapping[str, Any]] = {}
    details = additive_result.get("katki_detaylari")
    if isinstance(details, Sequence) and not isinstance(details, (str, bytes)):
        for det in details:
            if not isinstance(det, Mapping) or "id" not in det:
                continue
            dose = det.get("uygulanan_doz")
            if (
                dose is None
                or isinstance(dose, (bool, np.bool_))
                or not isinstance(dose, (int, float, np.integer, np.floating))
            ):
                continue
            dose_f = float(dose)
            if not math.isfinite(dose_f) or dose_f <= 0.0:
                continue
            aid = str(det["id"])
            active_ids.add(aid)
            details_by_id[aid] = det
        if len(active_ids) == 0:
            net_ch4_pct = None
    else:
        selected = additive_result.get("selected_ids")
        if isinstance(selected, Sequence) and not isinstance(selected, (str, bytes)):
            for aid in selected:
                active_ids.add(str(aid))

    return active_ids, details_by_id, net_ch4_pct


def evaluate_microbiome_modulation(
    ration_stats: Mapping[str, Any],
    additive_result: Mapping[str, Any] | None = None,
    bolus_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Produce a literature-based mechanistic proxy panel for rumen microbiome modulation."""
    if not isinstance(ration_stats, Mapping):
        raise ValueError("ration_stats sözlük (mapping) olmalıdır.")

    pct_keys = (
        "ndf_pct",
        "nisasta_pct",
        "hp_pct",
        "kaba_yem_orani_pct",
        "pendf_1_18_pct",
        "nfc_pct",
    )
    required_keys = ("dmi_kg",) + pct_keys
    for key in required_keys:
        if key not in ration_stats:
            raise ValueError(f"ration_stats içinde zorunlu '{key}' anahtarı eksik.")

    dmi_kg = _require_finite_float(ration_stats["dmi_kg"], "dmi_kg")
    if dmi_kg <= 0.0:
        raise ValueError(f"dmi_kg pozitif olmalıdır, verilen: {dmi_kg}")

    pct_vals: dict[str, float] = {}
    for key in pct_keys:
        fval = _require_finite_float(ration_stats[key], key)
        if not (0.0 <= fval <= 100.0):
            raise ValueError(f"{key} [0.0, 100.0] aralığında olmalıdır, verilen: {fval}")
        pct_vals[key] = fval

    ndf_pct = pct_vals["ndf_pct"]
    nisasta_pct = pct_vals["nisasta_pct"]
    hp_pct = pct_vals["hp_pct"]
    kaba_pct = pct_vals["kaba_yem_orani_pct"]
    pendf_1_18 = pct_vals["pendf_1_18_pct"]
    nfc_pct = pct_vals["nfc_pct"]
    if "ee_pct" in ration_stats and ration_stats["ee_pct"] is not None:
        ee_pct = _require_finite_float(ration_stats["ee_pct"], "ee_pct")
        if not (0.0 <= ee_pct <= 100.0):
            raise ValueError(f"ee_pct [0.0, 100.0] aralığında olmalıdır, verilen: {ee_pct}")
    else:
        ee_pct = 3.5

    active_ids, details_by_id, net_ch4_pct = _extract_active_additives(additive_result)
    has_asp = "asparagopsis_kirmizi_deniz_yosunu" in active_ids
    has_ct = "kondanse_tanenler_ct" in active_ids
    has_eo = "esansiyel_yag_karisimlari_eo" in active_ids
    has_yeast = "saccharomyces_cerevisiae_canli_maya" in active_ids
    has_dfm = "cok_suslu_bakteriyel_probiyotikler_dfm" in active_ids

    ct_dose: float | None = None
    if has_ct and "kondanse_tanenler_ct" in details_by_id:
        raw_ct_dose = details_by_id["kondanse_tanenler_ct"].get("uygulanan_doz")
        if isinstance(raw_ct_dose, (int, float)) and not isinstance(raw_ct_dose, bool):
            ct_dose = float(raw_ct_dose)

    sara_risk: str | None = None
    if bolus_summary is not None:
        if not isinstance(bolus_summary, Mapping):
            raise ValueError("bolus_summary sözlük (mapping) veya None olmalıdır.")
        raw_risk = bolus_summary.get("risk_seviyesi")
        sara_risk = str(raw_risk) if raw_risk is not None else None

    veteriner_yorumlar: list[str] = []

    # 1. Metanojenik arkeler (higher score = more active methanogenesis; suppressed = lower score)
    met_score = 72.0
    if kaba_pct >= 55.0:
        met_score += 8.0
    elif kaba_pct < 42.0:
        met_score -= 8.0
    if ndf_pct >= 34.0:
        met_score += 6.0
    elif ndf_pct < 29.0:
        met_score -= 6.0

    if net_ch4_pct is not None and net_ch4_pct > 0.0:
        met_score -= net_ch4_pct * 1.65
    if has_asp:
        met_score -= 10.0
    if has_ct:
        met_score -= 6.0
    if has_eo:
        met_score -= 5.0
    if has_dfm:
        met_score -= 5.0
    met_score = _clamp(met_score, 0.0, 100.0)

    has_antimethanogen = has_asp or has_ct or has_eo or has_dfm
    if has_antimethanogen or (net_ch4_pct is not None and net_ch4_pct >= 6.0):
        met_yon = "baskilanmis"
    elif met_score >= 76.0:
        met_yon = "desteklenmis"
    else:
        met_yon = "dengeli"

    met_parts: list[str] = []
    if has_asp:
        met_parts.append("Asparagopsis bromoform (CHBr3) aracılığıyla MCR enzimini doğrudan inhibe eder")
    if has_ct:
        met_parts.append("CT metanojenleri ve protozoaları baskılayarak H2 üretimini azaltır")
    if has_eo:
        met_parts.append("EO karışımı protozoal simbiyontları ve H2 üreten Gram+ florayı sınırlar")
    if has_dfm:
        met_parts.append("Çok suşlu DFM propiyonat/asetojenez üzerinden H2 rekabeti oluşturur")
    if net_ch4_pct is not None:
        met_parts.append(f"tahmini CH4 azalımı %{net_ch4_pct:.2f}")
    elif active_ids:
        met_parts.append("net CH4 azaltım yüzdesi belirsiz (None)")
    if not met_parts:
        met_parts.append(
            f"doğrudan antimethanogen seçilmedi; kaba yem oranı (%{kaba_pct:.1f}) ve NDF (%{ndf_pct:.1f}) bazal metanojenezi belirler"
        )
    met_note = "; ".join(met_parts) + "."

    # 2. Selülolitik bakteriler
    sel_score = 62.0
    if pendf_1_18 >= 26.0:
        sel_score += 10.0
    elif pendf_1_18 >= 22.0:
        sel_score += 4.0
    elif pendf_1_18 >= 18.0:
        sel_score -= 16.0
    else:
        sel_score -= 26.0

    if kaba_pct >= 45.0:
        sel_score += 6.0
    elif kaba_pct >= 40.0:
        sel_score += 2.0
    else:
        sel_score -= 12.0

    if nisasta_pct > 28.0:
        sel_score -= 14.0
    elif nisasta_pct > 26.0:
        sel_score -= 7.0
    elif nisasta_pct <= 24.0:
        sel_score += 4.0

    if nfc_pct > 40.0:
        sel_score -= 8.0
    elif nfc_pct > 37.5:
        sel_score -= 4.0

    if ee_pct > 6.0:
        sel_score -= 10.0
    elif ee_pct > 5.0:
        sel_score -= 4.0

    if has_yeast:
        sel_score += 10.0
    if has_ct and ct_dose is not None and ct_dose > 12.0:
        sel_score -= 6.0

    if sara_risk == "YUKSEK_SARA":
        sel_score -= 30.0
    elif sara_risk == "ORTA":
        sel_score -= 14.0
    elif sara_risk == "DUSUK":
        sel_score += 4.0
    sel_score = _clamp(sel_score, 0.0, 100.0)

    if sel_score < 45.0 or (sara_risk == "YUKSEK_SARA" and nisasta_pct >= 26.0):
        sel_yon = "risk_altinda"
    elif sel_score >= 74.0:
        sel_yon = "desteklenmis"
    elif sel_score < 55.0:
        sel_yon = "baskilanmis"
    else:
        sel_yon = "dengeli"

    sel_parts = [
        f"peNDF>1.18 %{pendf_1_18:.1f}, kaba yem %{kaba_pct:.1f} ve nişasta %{nisasta_pct:.1f}"
    ]
    if has_yeast:
        sel_parts.append("canlı maya (S. cerevisiae) eser O2'yi temizleyip pH stabilizasyonu ile lif sindirimini destekler")
    if has_ct and ct_dose is not None and ct_dose > 12.0:
        sel_parts.append(
            f"CT dozu ({ct_dose:.1f} g/kg KM > 12 g/kg KM) konsantre özütte lif sindirilebilirliğini baskılayabilir"
        )
    if ee_pct > 6.0:
        sel_parts.append("yüksek ham yağ (EE > %6) selülolitik bakterileri baskılama riski taşır")
    if sara_risk == "YUKSEK_SARA":
        sel_parts.append("bolus verisinde YUKSEK_SARA saptandı; selülolitik flora ciddi risk altında")
    elif sara_risk == "ORTA":
        sel_parts.append("bolus verisinde ORTA asidoz riski selülolitik aktiviteyi zorlayabilir")
    sel_note = "; ".join(sel_parts) + "."

    # 3. Laktat kullanıcıları ve propiyonat yolu
    lac_score = 62.0
    if has_dfm:
        lac_score += 14.0
    if has_yeast:
        lac_score += 10.0
    if has_asp:
        lac_score += 4.0
    if has_eo:
        lac_score += 4.0
    if has_ct:
        lac_score += 3.0

    if nisasta_pct > 28.0 and pendf_1_18 < 22.0:
        lac_score -= 18.0
    elif nisasta_pct > 26.0 and pendf_1_18 < 24.0:
        lac_score -= 8.0
    if sara_risk == "YUKSEK_SARA":
        lac_score -= 22.0
    elif sara_risk == "ORTA":
        lac_score -= 9.0
    elif sara_risk == "DUSUK":
        lac_score += 3.0
    lac_score = _clamp(lac_score, 0.0, 100.0)

    if sara_risk == "YUKSEK_SARA" or lac_score < 45.0:
        lac_yon = "risk_altinda"
    elif lac_score >= 74.0:
        lac_yon = "desteklenmis"
    elif lac_score < 55.0:
        lac_yon = "baskilanmis"
    else:
        lac_yon = "dengeli"

    lac_parts = [f"nişasta (%{nisasta_pct:.1f}) / peNDF>1.18 (%{pendf_1_18:.1f}) dengesi"]
    if has_dfm:
        lac_parts.append("DFM (Propionibacterium/M. elsdenii) laktat tüketimi ve propiyonat yönelimini artırır")
    if has_yeast:
        lac_parts.append("canlı maya laktik asit birikimini sınırlayarak M. elsdenii aktivitesini destekler")
    if sara_risk == "YUKSEK_SARA":
        lac_parts.append("YUKSEK_SARA koşullarında laktat birikim riski yüksektir")
    lac_note = "; ".join(lac_parts) + "."

    # 4. Protozoa ve proteoliz dengesi
    prot_score = 62.0
    if 16.0 <= hp_pct <= 17.5:
        prot_score += 6.0
    elif hp_pct > 18.5:
        prot_score -= 10.0
    elif hp_pct < 15.0:
        prot_score -= 6.0

    if has_ct:
        prot_score += 12.0
    if has_eo:
        prot_score += 10.0
    if has_yeast:
        prot_score += 3.0
    if sara_risk == "YUKSEK_SARA":
        prot_score -= 14.0
    elif sara_risk == "ORTA":
        prot_score -= 6.0
    prot_score = _clamp(prot_score, 0.0, 100.0)

    if prot_score < 45.0:
        prot_yon = "risk_altinda"
    elif prot_score >= 74.0:
        prot_yon = "desteklenmis"
    elif has_ct or has_eo:
        prot_yon = "dengeli"
    else:
        prot_yon = "dengeli"

    prot_parts = [f"diyet HP %{hp_pct:.1f}"]
    if has_ct:
        prot_parts.append("CT protein bağlayarak ruminal NH3-N/idrar azotu kaybını ve protozoayı azaltır")
    if has_eo:
        prot_parts.append("EO protozoa popülasyonunu (-%17.4 ref.) ve aşırı deaminasyonu baskılar")
    if hp_pct > 18.5:
        prot_parts.append("yüksek HP düzeyi üre/amonyak yükünü ve azot atılımını artırabilir")
    if sara_risk == "YUKSEK_SARA":
        prot_parts.append("düşük rumen pH'sı mikrobiyal protein sentezini bozma riski taşır")
    prot_note = "; ".join(prot_parts) + "."

    # Estimated Acetate:Propionate ratio proxy (clamped to [1.8, 4.5])
    ap_ratio = (
        2.35
        + 0.022 * (kaba_pct - 45.0)
        + 0.018 * (ndf_pct - 31.0)
        - 0.032 * (nisasta_pct - 23.0)
    )
    if has_asp:
        ap_ratio -= 0.35
    if has_dfm:
        ap_ratio -= 0.16
    if has_eo:
        ap_ratio -= 0.12
    if has_ct:
        ap_ratio -= 0.10
    if has_yeast:
        ap_ratio += 0.04
    ap_ratio = _clamp(ap_ratio, 1.8, 4.5)

    # H2 sink balance
    if has_asp or (net_ch4_pct is not None and net_ch4_pct >= 20.0):
        h2_yutak_dengesi = "metanojen_baskili_h2_birikim_izlenmeli"
        veteriner_yorumlar.append(
            "Güçlü metanojenez inhibisyonu çözünmüş H2 kısmi basıncını artırabilir; "
            "propiyonat yutağı ve rumen pH'sı yakından izlenmelidir."
        )
    elif has_dfm or has_eo or has_ct or (net_ch4_pct is not None and net_ch4_pct >= 6.0) or ap_ratio < 2.45:
        h2_yutak_dengesi = "propiyonat_lehine_kayma"
        veteriner_yorumlar.append(
            "Hidrojen akışı metanojenezden propiyonat ve alternatif yutaklara doğru kaymaktadır."
        )
    else:
        h2_yutak_dengesi = "dengeli"
        veteriner_yorumlar.append(
            "Rumen H2 yutak dengesi bazal fermentasyon aralığındadır."
        )

    # Overall microbiome health score [0.0, 100.0]
    h2_balance_component = 80.0
    if h2_yutak_dengesi == "metanojen_baskili_h2_birikim_izlenmeli":
        h2_balance_component = 58.0
    elif h2_yutak_dengesi == "propiyonat_lehine_kayma":
        h2_balance_component = 84.0
    if net_ch4_pct is not None and net_ch4_pct > 0.0 and not has_asp:
        h2_balance_component = _clamp(h2_balance_component + min(6.0, net_ch4_pct * 0.3), 0.0, 100.0)

    saglik_skoru = _clamp(
        0.40 * sel_score + 0.30 * lac_score + 0.20 * prot_score + 0.10 * h2_balance_component,
        0.0,
        100.0,
    )

    if sel_yon == "risk_altinda":
        veteriner_yorumlar.append(
            "Selülolitik bakteri grubu risk altında: efektif lif (peNDF) artırımı, nişasta düşürme ve canlı maya/tampon desteği önerilir."
        )
    if has_yeast:
        veteriner_yorumlar.append(
            "Canlı maya (S. cerevisiae) rumen anaerob ortamını ve pH kararlılığını destekleyerek lif sindirim direncini artırır."
        )
    if has_ct and ct_dose is not None and ct_dose > 12.0:
        veteriner_yorumlar.append(
            "Kondanse tanen dozu 12 g/kg KM üzerinde olduğundan lif ve organik madde sindirilebilirliği takip edilmelidir."
        )
    if net_ch4_pct is None and active_ids:
        veteriner_yorumlar.append(
            "Seçili katkı sonucunda net CH4 azaltım yüzdesi bilinmediğinden (None) metanojen baskılanması yalnızca nitel mekanizma üzerinden değerlendirildi."
        )

    return {
        "model_tipi": "mekanistik_literatur_proxy",
        "bilimsel_uyari": SCIENTIFIC_DISCLAIMER,
        "fonksiyonel_gruplar": {
            "metanojenik_arkeler": {
                "skor": round(met_score, 2),
                "yon": met_yon,
                "mekanizma_notu": met_note,
            },
            "selulolitik_bakteriler": {
                "skor": round(sel_score, 2),
                "yon": sel_yon,
                "mekanizma_notu": sel_note,
            },
            "laktat_kullanicilari_ve_propiyonat": {
                "skor": round(lac_score, 2),
                "yon": lac_yon,
                "mekanizma_notu": lac_note,
            },
            "protozoa_ve_proteoliz_dengesi": {
                "skor": round(prot_score, 2),
                "yon": prot_yon,
                "mekanizma_notu": prot_note,
            },
        },
        "tahmini_asetat_propiyonat_orani": round(ap_ratio, 3),
        "h2_yutak_dengesi": h2_yutak_dengesi,
        "mikrobiyom_saglik_skoru_0_100": round(saglik_skoru, 2),
        "veteriner_yorumlar": veteriner_yorumlar,
    }

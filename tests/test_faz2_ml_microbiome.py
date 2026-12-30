"""Unit and edge-case tests for Phase 2 Step 2.2: ML model & microbiome/SARA panel."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

import src
from src import (
    AnimalProfile,
    HybridMethaneMLModel,
    apply_additives,
    detect_bolus_anomalies,
    evaluate_bolus_sara_risk,
    evaluate_microbiome_modulation,
    evaluate_ration_nutrients,
    generate_physics_informed_cohort,
    generate_synthetic_bolus_day,
    get_default_hybrid_model,
    load_additives,
    load_constraints,
    load_feeds,
    predict_enteric_methane,
)

BALANCED_TMR_KM = {
    "Mısır Silajı": 7.50,
    "Yonca Kuru Otu": 3.00,
    "Buğday Samanı": 0.50,
    "Arpa (Tane)": 3.00,
    "Mısır (Tane)": 3.50,
    "Soya Küspesi (%44)": 1.80,
    "Ayçiçeği Küspesi (%30)": 1.00,
    "Buğday Kepeği": 1.20,
    "Pamuk Tohumu Küspesi": 0.85,
    "Kalsiyum Karbonat (Mermer Tozu)": 0.15,
}


@pytest.fixture(scope="module")
def core_context():
    feeds = load_feeds()
    additives = load_additives()
    constraints = load_constraints()
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(BALANCED_TMR_KM, feeds, milk_L=profile.milk_L)
    base_ch4 = predict_enteric_methane(stats, profile)["niu_eu_animal_c"]["ch4_g_day"]
    return {
        "feeds": feeds,
        "additives": additives,
        "constraints": constraints,
        "profile": profile,
        "stats": stats,
        "base_ch4": base_ch4,
    }


# --- 1..7: Synthetic Bolus Telemetry & Clinical SARA Tests ---


def test_synthetic_bolus_scenarios_determinism_and_validation() -> None:
    for scenario in ("saglikli", "sinirda_sara", "siddetli_sara", "isi_stresi"):
        d1 = generate_synthetic_bolus_day(scenario=scenario, seed=42, sample_interval_minutes=10.0)
        d2 = generate_synthetic_bolus_day(scenario=scenario, seed=42, sample_interval_minutes=10.0)
        assert d1 == d2
        assert d1["veri_kaynagi"] == "sentetik_demo_telemetri"
        assert d1["senaryo"] == scenario
        assert len(d1["zaman_dk"]) == 144
        assert len(d1["ph_serisi"]) == 144
        assert len(d1["sicaklik_c_serisi"]) == 144

    with pytest.raises(ValueError, match="Geçersiz senaryo"):
        generate_synthetic_bolus_day(scenario="bilinmeyen")
    with pytest.raises(ValueError, match="sample_interval_minutes"):
        generate_synthetic_bolus_day(scenario="saglikli", sample_interval_minutes=0.0)
    with pytest.raises(ValueError, match="sample_interval_minutes"):
        generate_synthetic_bolus_day(scenario="saglikli", sample_interval_minutes=-5.0)
    with pytest.raises(ValueError, match="seed"):
        generate_synthetic_bolus_day(scenario="saglikli", seed=True)  # type: ignore[arg-type]


def test_bolus_sara_saglikli_low_risk(core_context) -> None:
    data = generate_synthetic_bolus_day("saglikli", seed=42)
    for loc in ("rumen", "retikuler"):
        res = evaluate_bolus_sara_risk(
            data["ph_serisi"],
            temp_series=data["sicaklik_c_serisi"],
            sensor_location=loc,
            constraints=core_context["constraints"],
        )
        assert res["risk_seviyesi"] == "DUSUK"
        assert res["plaizier_2008_tetiklendi"] is False
        assert res["zebeli_2008_2012_tetiklendi"] is False
        assert res["plaizier_2008_uygulanabilir"] is (loc == "rumen")
        assert res["gozlem_suresi_saat"] == pytest.approx(24.0)
        assert res["sicaklik_istatistikleri"]["isi_stresi_veya_ates_uyarisi"] is False
        assert res["sicaklik_istatistikleri"]["su_icme_olayi_sayisi"] >= 1
        assert len(res["klinik_aksiyon_onerileri"]) >= 1


def test_bolus_sara_sinirda_moderate_risk(core_context) -> None:
    data = generate_synthetic_bolus_day("sinirda_sara", seed=42)
    for loc in ("rumen", "retikuler"):
        res = evaluate_bolus_sara_risk(
            data["ph_serisi"],
            temp_series=data["sicaklik_c_serisi"],
            sensor_location=loc,
            constraints=core_context["constraints"],
        )
        assert res["risk_seviyesi"] == "ORTA"
        assert res["plaizier_2008_tetiklendi"] is False
        assert res["zebeli_2008_2012_tetiklendi"] is False


def test_bolus_sara_siddetli_rumen_vs_retikuler(core_context) -> None:
    data = generate_synthetic_bolus_day("siddetli_sara", seed=42)

    rumen_res = evaluate_bolus_sara_risk(
        data["ph_serisi"],
        temp_series=data["sicaklik_c_serisi"],
        sensor_location="rumen",
        constraints=core_context["constraints"],
    )
    assert rumen_res["risk_seviyesi"] == "YUKSEK_SARA"
    assert rumen_res["plaizier_2008_uygulanabilir"] is True
    assert rumen_res["plaizier_2008_tetiklendi"] is True
    assert rumen_res["zebeli_2008_2012_tetiklendi"] is True

    ret_res = evaluate_bolus_sara_risk(
        data["ph_serisi"],
        temp_series=data["sicaklik_c_serisi"],
        sensor_location="retikuler",
        constraints=core_context["constraints"],
    )
    assert ret_res["risk_seviyesi"] == "YUKSEK_SARA"
    assert ret_res["plaizier_2008_uygulanabilir"] is False
    assert ret_res["plaizier_2008_tetiklendi"] is False
    assert ret_res["zebeli_2008_2012_tetiklendi"] is True
    assert any("0.2" in w and "Zebeli" in w for w in ret_res["uyarilar"])


def test_bolus_sara_short_observation_no_extrapolation(core_context) -> None:
    # 6 hours of low pH (36 points * 10 min = 360 min); < 20 h must warn and not extrapolate
    short_ph = [5.75] * 36
    res = evaluate_bolus_sara_risk(
        short_ph,
        sample_interval_minutes=10.0,
        sensor_location="rumen",
        constraints=core_context["constraints"],
    )
    assert res["gozlem_suresi_saat"] == pytest.approx(6.0)
    assert res["ph_istatistikleri"]["ph_5_8_alti_dk"] == pytest.approx(360.0)
    assert res["sicaklik_istatistikleri"] is None
    assert any("24 saat" in w and "ekstrapole" in w for w in res["uyarilar"])


def test_bolus_sara_heat_stress_ignores_drinking_dips(core_context) -> None:
    data = generate_synthetic_bolus_day("isi_stresi", seed=42)
    res = evaluate_bolus_sara_risk(
        data["ph_serisi"],
        temp_series=data["sicaklik_c_serisi"],
        sensor_location="retikuler",
        constraints=core_context["constraints"],
    )
    tstats = res["sicaklik_istatistikleri"]
    assert tstats is not None
    assert tstats["su_icme_olayi_sayisi"] >= 3
    assert tstats["min_c"] < 36.0
    assert tstats["ortalama_fizyolojik_c"] > 39.8
    assert tstats["maks_c"] >= 40.5
    assert tstats["isi_stresi_veya_ates_uyarisi"] is True
    assert any("Isı stresi veya ateş" in w for w in res["uyarilar"])


def test_bolus_sara_invalid_inputs_raise_value_error(core_context) -> None:
    constraints = core_context["constraints"]
    with pytest.raises(ValueError, match="boş"):
        evaluate_bolus_sara_risk([], constraints=constraints)
    with pytest.raises(ValueError, match="NaN/Inf"):
        evaluate_bolus_sara_risk([6.2, float("nan"), 6.3], constraints=constraints)
    with pytest.raises(ValueError, match="NaN/Inf"):
        evaluate_bolus_sara_risk([6.2, float("inf"), 6.3], constraints=constraints)
    with pytest.raises(ValueError, match="fizyolojik aralık"):
        evaluate_bolus_sara_risk([2.0, 6.2, 6.3], constraints=constraints)
    with pytest.raises(ValueError, match="fizyolojik aralık"):
        evaluate_bolus_sara_risk([6.2, 9.5, 6.3], constraints=constraints)
    with pytest.raises(ValueError, match="sample_interval_minutes"):
        evaluate_bolus_sara_risk([6.2, 6.3], sample_interval_minutes=-10.0, constraints=constraints)
    with pytest.raises(ValueError, match="sensor_location"):
        evaluate_bolus_sara_risk([6.2, 6.3], sensor_location="abomasum", constraints=constraints)
    with pytest.raises(ValueError, match="eşleşmiyor"):
        evaluate_bolus_sara_risk(
            [6.2] * 6, temp_series=[38.9] * 5, constraints=constraints
        )
    with pytest.raises(ValueError, match="NaN/Inf"):
        evaluate_bolus_sara_risk(
            [6.2] * 6,
            temp_series=[38.9, float("nan"), 39.0, 38.8, 38.9, 39.0],
            constraints=constraints,
        )
    with pytest.raises(ValueError, match="fizyolojik aralık"):
        evaluate_bolus_sara_risk(
            [6.2] * 6,
            temp_series=[38.9, 48.0, 39.0, 38.8, 38.9, 39.0],
            constraints=constraints,
        )


# --- 8..12: Microbiome Modulation Proxy Tests ---


def test_microbiome_transparency_and_bounds(core_context) -> None:
    res = evaluate_microbiome_modulation(core_context["stats"])
    assert res["model_tipi"] == "mekanistik_literatur_proxy"
    assert "16S rRNA" in res["bilimsel_uyari"]
    assert "metagenomik" in res["bilimsel_uyari"]
    assert 1.8 <= res["tahmini_asetat_propiyonat_orani"] <= 4.5
    assert 0.0 <= res["mikrobiyom_saglik_skoru_0_100"] <= 100.0
    expected_groups = {
        "metanojenik_arkeler",
        "selulolitik_bakteriler",
        "laktat_kullanicilari_ve_propiyonat",
        "protozoa_ve_proteoliz_dengesi",
    }
    assert set(res["fonksiyonel_gruplar"].keys()) == expected_groups
    for grp in res["fonksiyonel_gruplar"].values():
        assert 0.0 <= grp["skor"] <= 100.0
        assert grp["yon"] in {"baskilanmis", "dengeli", "desteklenmis", "risk_altinda"}
        assert isinstance(grp["mekanizma_notu"], str) and grp["mekanizma_notu"]


def test_microbiome_handles_none_additive_and_none_ch4(core_context) -> None:
    stats = core_context["stats"]
    res_none = evaluate_microbiome_modulation(stats, additive_result=None, bolus_summary=None)
    assert 0.0 <= res_none["mikrobiyom_saglik_skoru_0_100"] <= 100.0

    # Simulate apply_additives output when net_ch4_azalma_pct is None
    none_ch4_additive = {
        "selected_ids": ["kondanse_tanenler_ct"],
        "net_ch4_azalma_pct": None,
        "katki_detaylari": [{"id": "kondanse_tanenler_ct", "uygulanan_doz": 15.0}],
    }
    res_unknown_ch4 = evaluate_microbiome_modulation(stats, additive_result=none_ch4_additive)
    assert res_unknown_ch4["fonksiyonel_gruplar"]["metanojenik_arkeler"]["yon"] == "baskilanmis"
    assert any("bilinmediğinden" in msg for msg in res_unknown_ch4["veteriner_yorumlar"])

    # Zero-dose additive must be treated as inactive
    zero_dose_asp = apply_additives(
        core_context["base_ch4"],
        stats,
        core_context["profile"],
        ["asparagopsis_kirmizi_deniz_yosunu"],
        mode="arge_simulasyon",
        additives_data=core_context["additives"],
        custom_doses={"asparagopsis_kirmizi_deniz_yosunu": 0.0},
    )
    res_zero = evaluate_microbiome_modulation(stats, additive_result=zero_dose_asp)
    assert res_zero["h2_yutak_dengesi"] != "metanojen_baskili_h2_birikim_izlenmeli"


def test_microbiome_live_yeast_improves_cellulolytic_and_health(core_context) -> None:
    stats = core_context["stats"]
    base_panel = evaluate_microbiome_modulation(stats)
    yeast_add = apply_additives(
        core_context["base_ch4"],
        stats,
        core_context["profile"],
        ["saccharomyces_cerevisiae_canli_maya"],
        additives_data=core_context["additives"],
    )
    yeast_panel = evaluate_microbiome_modulation(stats, additive_result=yeast_add)

    assert (
        yeast_panel["fonksiyonel_gruplar"]["selulolitik_bakteriler"]["skor"]
        > base_panel["fonksiyonel_gruplar"]["selulolitik_bakteriler"]["skor"]
    )
    assert (
        yeast_panel["fonksiyonel_gruplar"]["laktat_kullanicilari_ve_propiyonat"]["skor"]
        > base_panel["fonksiyonel_gruplar"]["laktat_kullanicilari_ve_propiyonat"]["skor"]
    )
    assert yeast_panel["mikrobiyom_saglik_skoru_0_100"] > base_panel["mikrobiyom_saglik_skoru_0_100"]


def test_microbiome_high_starch_severe_sara_puts_cellulolytic_at_risk(core_context) -> None:
    high_starch_stats = dict(
        core_context["stats"],
        nisasta_pct=30.5,
        nfc_pct=41.5,
        pendf_1_18_pct=19.0,
        kaba_yem_orani_pct=38.0,
    )
    bolus = generate_synthetic_bolus_day("siddetli_sara", seed=42)
    summary = evaluate_bolus_sara_risk(
        bolus["ph_serisi"],
        temp_series=bolus["sicaklik_c_serisi"],
        sensor_location="rumen",
        constraints=core_context["constraints"],
    )
    panel = evaluate_microbiome_modulation(high_starch_stats, bolus_summary=summary)
    assert panel["fonksiyonel_gruplar"]["selulolitik_bakteriler"]["yon"] == "risk_altinda"
    assert panel["fonksiyonel_gruplar"]["selulolitik_bakteriler"]["skor"] < 45.0
    assert panel["fonksiyonel_gruplar"]["laktat_kullanicilari_ve_propiyonat"]["yon"] == "risk_altinda"


def test_microbiome_additive_directional_effects(core_context) -> None:
    stats = core_context["stats"]
    profile = core_context["profile"]
    additives = core_context["additives"]
    base_ch4 = core_context["base_ch4"]
    base_panel = evaluate_microbiome_modulation(stats)

    asp = apply_additives(
        base_ch4,
        stats,
        profile,
        ["asparagopsis_kirmizi_deniz_yosunu"],
        mode="arge_simulasyon",
        additives_data=additives,
    )
    asp_panel = evaluate_microbiome_modulation(stats, additive_result=asp)
    assert asp_panel["h2_yutak_dengesi"] == "metanojen_baskili_h2_birikim_izlenmeli"
    assert (
        asp_panel["fonksiyonel_gruplar"]["metanojenik_arkeler"]["skor"]
        < base_panel["fonksiyonel_gruplar"]["metanojenik_arkeler"]["skor"]
    )
    assert (
        asp_panel["tahmini_asetat_propiyonat_orani"]
        < base_panel["tahmini_asetat_propiyonat_orani"]
    )

    ct = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 15.0},
    )
    ct_panel = evaluate_microbiome_modulation(stats, additive_result=ct)
    assert ct_panel["fonksiyonel_gruplar"]["metanojenik_arkeler"]["yon"] == "baskilanmis"
    assert (
        ct_panel["fonksiyonel_gruplar"]["protozoa_ve_proteoliz_dengesi"]["skor"]
        > base_panel["fonksiyonel_gruplar"]["protozoa_ve_proteoliz_dengesi"]["skor"]
    )
    assert any("12 g/kg KM" in msg for msg in ct_panel["veteriner_yorumlar"])

    eo = apply_additives(
        base_ch4,
        stats,
        profile,
        ["esansiyel_yag_karisimlari_eo"],
        additives_data=additives,
    )
    eo_panel = evaluate_microbiome_modulation(stats, additive_result=eo)
    assert eo_panel["fonksiyonel_gruplar"]["metanojenik_arkeler"]["yon"] == "baskilanmis"
    assert (
        eo_panel["fonksiyonel_gruplar"]["protozoa_ve_proteoliz_dengesi"]["skor"]
        > base_panel["fonksiyonel_gruplar"]["protozoa_ve_proteoliz_dengesi"]["skor"]
    )

    dfm = apply_additives(
        base_ch4,
        stats,
        profile,
        ["cok_suslu_bakteriyel_probiyotikler_dfm"],
        additives_data=additives,
    )
    dfm_panel = evaluate_microbiome_modulation(stats, additive_result=dfm)
    assert dfm_panel["h2_yutak_dengesi"] == "propiyonat_lehine_kayma"
    assert (
        dfm_panel["fonksiyonel_gruplar"]["laktat_kullanicilari_ve_propiyonat"]["skor"]
        > base_panel["fonksiyonel_gruplar"]["laktat_kullanicilari_ve_propiyonat"]["skor"]
    )


# --- 13..18: Hybrid ML Model & Bolus Anomaly Detection Tests ---


def test_cohort_ranges_and_hybrid_ml_metrics() -> None:
    X1, y1 = generate_physics_informed_cohort(n_samples=600, random_state=42)
    X2, y2 = generate_physics_informed_cohort(n_samples=600, random_state=42)
    assert X1.equals(X2)
    assert y1.equals(y2)
    assert X1["dmi_kg"].between(14.0, 30.0).all()
    assert X1["ndf_pct"].between(26.0, 44.0).all()
    assert X1["ee_pct"].between(2.0, 6.5).all()
    assert X1["nisasta_pct"].between(14.0, 32.0).all()
    assert X1["hp_pct"].between(13.0, 20.0).all()
    assert X1["kaba_yem_orani_pct"].between(35.0, 70.0).all()
    assert X1["bw_kg"].between(520.0, 780.0).all()
    assert X1["milk_L"].between(15.0, 50.0).all()
    assert X1["milk_fat_pct"].between(3.0, 4.6).all()
    assert X1["mean_rumen_ph"].between(5.6, 6.6).all()

    t0 = time.perf_counter()
    model = HybridMethaneMLModel(n_samples=600, random_state=42)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0

    metrics = model.model_metrikleri
    assert metrics["r2"] > 0.85
    assert metrics["rmspe_pct"] < 12.0
    assert metrics["kapsama_orani_80_pct"] >= 0.75
    assert metrics["n_egitim"] == 360
    assert metrics["n_kalibrasyon"] == 120
    assert metrics["n_test"] == 120


def test_hybrid_ml_predict_full_and_minimal_stats(core_context) -> None:
    model = get_default_hybrid_model()
    stats = core_context["stats"]
    profile = core_context["profile"]

    full_pred = model.predict(stats, profile, mean_rumen_ph=6.20)
    minimal_stats = {
        k: stats[k]
        for k in ("dmi_kg", "ndf_pct", "ee_pct", "nisasta_pct", "hp_pct", "kaba_yem_orani_pct")
    }
    min_pred = model.predict(minimal_stats, profile, mean_rumen_ph=6.20)

    assert full_pred["ml_ch4_g_gun"] == pytest.approx(min_pred["ml_ch4_g_gun"])
    assert full_pred["niu_2018_referans_g_gun"] == pytest.approx(
        min_pred["niu_2018_referans_g_gun"]
    )
    assert full_pred["hibrit_fark_g_gun"] == pytest.approx(
        full_pred["ml_ch4_g_gun"] - full_pred["niu_2018_referans_g_gun"]
    )
    lo = full_pred["tahmin_araligi_80_pct"]["alt_g_gun"]
    hi = full_pred["tahmin_araligi_80_pct"]["ust_g_gun"]
    assert lo <= full_pred["ml_ch4_g_gun"] <= hi
    assert sum(full_pred["ozellik_onemleri"].values()) == pytest.approx(1.0)
    assert full_pred["egitim_veri_kaynagi"] == "sentetik_fizik_tabanli_kohort_niu2018_ipcc"
    assert "GreenFeed" in full_pred["veri_kaynagi_notu"]


def test_hybrid_ml_monotonic_response_dmi_and_bw(core_context) -> None:
    model = get_default_hybrid_model()
    stats = core_context["stats"]
    profile = core_context["profile"]

    low_dmi = dict(stats, dmi_kg=18.0)
    high_dmi = dict(stats, dmi_kg=26.0)
    assert (
        model.predict(high_dmi, profile)["ml_ch4_g_gun"]
        > model.predict(low_dmi, profile)["ml_ch4_g_gun"]
    )

    light_cow = AnimalProfile(bw_kg=560.0)
    heavy_cow = AnimalProfile(bw_kg=740.0)
    assert (
        model.predict(stats, heavy_cow)["ml_ch4_g_gun"]
        > model.predict(stats, light_cow)["ml_ch4_g_gun"]
    )


def test_hybrid_ml_predict_invalid_inputs_raise_value_error(core_context) -> None:
    model = get_default_hybrid_model()
    stats = core_context["stats"]
    profile = core_context["profile"]

    missing = {k: v for k, v in stats.items() if k != "ndf_pct"}
    with pytest.raises(ValueError, match="ndf_pct"):
        model.predict(missing, profile)

    with pytest.raises(ValueError, match="NaN/Inf"):
        model.predict(dict(stats, dmi_kg=float("nan")), profile)

    with pytest.raises(ValueError, match="dmi_kg"):
        model.predict(dict(stats, dmi_kg=0.0), profile)

    with pytest.raises(ValueError, match="mean_rumen_ph"):
        model.predict(stats, profile, mean_rumen_ph=2.5)

    with pytest.raises(ValueError, match="mean_rumen_ph"):
        model.predict(stats, profile, mean_rumen_ph=math.inf)


def test_detect_bolus_anomalies_spikes_and_validation() -> None:
    ph = [6.35] * 40
    temp = [38.9] * 40
    ph[12] = 5.15  # acute pH crash
    temp[27] = 40.9  # fever spike

    res = detect_bolus_anomalies(ph, temp_series=temp, contamination=0.05, random_state=42)
    assert res["toplam_nokta"] == 40
    assert res["yontem"] == "isolation_forest_ve_klinik_esik"
    assert res["anomali_sayisi"] == len(res["anomali_indeksleri"])
    assert res["anomali_orani_pct"] == pytest.approx((res["anomali_sayisi"] / 40.0) * 100.0)
    assert 12 in res["anomali_indeksleri"]
    assert 27 in res["anomali_indeksleri"]

    with pytest.raises(ValueError, match="en az 6"):
        detect_bolus_anomalies([6.2, 6.3, 6.4, 6.2, 6.1])
    with pytest.raises(ValueError, match="NaN/Inf"):
        detect_bolus_anomalies([6.2, 6.3, float("nan"), 6.2, 6.1, 6.2])
    with pytest.raises(ValueError, match="eşleşmiyor"):
        detect_bolus_anomalies([6.2] * 8, temp_series=[38.9] * 7)


def test_default_model_cache_and_package_exports() -> None:
    m1 = get_default_hybrid_model()
    m2 = get_default_hybrid_model()
    assert m1 is m2

    for sym in (
        "evaluate_bolus_sara_risk",
        "generate_synthetic_bolus_day",
        "evaluate_microbiome_modulation",
        "HybridMethaneMLModel",
        "generate_physics_informed_cohort",
        "detect_bolus_anomalies",
        "get_default_hybrid_model",
    ):
        assert hasattr(src, sym)
        assert sym in src.__all__


# --- v2.2.1 Hardening Regression Tests ---


def test_v2_2_1_microbiome_strict_validation_and_inactive_additive_ignored(core_context) -> None:
    stats = core_context["stats"]
    baseline = evaluate_microbiome_modulation(stats)

    # uygulanan_doz=None and uygulanan_doz=0.0 must be completely ignored (identical to None)
    inactive_none_dose = {
        "selected_ids": ["asparagopsis_kirmizi_deniz_yosunu"],
        "net_ch4_azalma_pct": 24.8,
        "katki_detaylari": [
            {"id": "asparagopsis_kirmizi_deniz_yosunu", "uygulanan_doz": None}
        ],
    }
    inactive_zero_dose = {
        "selected_ids": ["kondanse_tanenler_ct"],
        "net_ch4_azalma_pct": 11.0,
        "katki_detaylari": [
            {"id": "kondanse_tanenler_ct", "uygulanan_doz": 0.0}
        ],
    }
    assert evaluate_microbiome_modulation(stats, additive_result=inactive_none_dose) == baseline
    assert evaluate_microbiome_modulation(stats, additive_result=inactive_zero_dose) == baseline

    # Strict validation of dmi_kg and percentage fields
    missing_dmi = {k: v for k, v in stats.items() if k != "dmi_kg"}
    with pytest.raises(ValueError, match="dmi_kg"):
        evaluate_microbiome_modulation(missing_dmi)
    with pytest.raises(ValueError, match="dmi_kg"):
        evaluate_microbiome_modulation(dict(stats, dmi_kg=0.0))
    with pytest.raises(ValueError, match="ndf_pct"):
        evaluate_microbiome_modulation(dict(stats, ndf_pct=-5.0))
    with pytest.raises(ValueError, match="nisasta_pct"):
        evaluate_microbiome_modulation(dict(stats, nisasta_pct=105.0))
    with pytest.raises(ValueError, match="nfc_pct"):
        evaluate_microbiome_modulation(dict(stats, nfc_pct=float("nan")))
    with pytest.raises(ValueError, match="hp_pct"):
        evaluate_microbiome_modulation(dict(stats, hp_pct=True))  # type: ignore[arg-type]


def test_v2_2_1_ml_ood_conformal_calibration_and_external_validation(core_context) -> None:
    model = get_default_hybrid_model()
    stats = core_context["stats"]
    profile = core_context["profile"]

    assert model.model_metrikleri["kapsama_orani_80_pct"] >= 0.75
    assert model.model_metrikleri["conformal_q_hat_g_day"] >= 0.0

    # In-domain check
    in_pred = model.predict(stats, profile, mean_rumen_ph=6.20)
    assert in_pred["egitim_araligi_icinde"] is True
    assert in_pred["aralik_disi_ozellikler"] == []
    assert in_pred["uyarilar"] == []
    assert in_pred["gercek_veri_dogrulamasi_yapildi"] is False
    assert (
        in_pred["tahmin_araligi_80_pct"]["alt_g_gun"]
        <= in_pred["ml_ch4_g_gun"]
        <= in_pred["tahmin_araligi_80_pct"]["ust_g_gun"]
    )

    # OOD check (DMI=38.0 and BW=900.0 outside cohort bounds)
    ood_stats = dict(stats, dmi_kg=38.0)
    ood_profile = AnimalProfile(bw_kg=900.0)
    ood_pred = model.predict(ood_stats, ood_profile, mean_rumen_ph=6.20)
    assert ood_pred["egitim_araligi_icinde"] is False
    assert "dmi_kg" in ood_pred["aralik_disi_ozellikler"]
    assert "bw_kg" in ood_pred["aralik_disi_ozellikler"]
    assert any("OOD" in w or "aralık dışı" in w.lower() for w in ood_pred["uyarilar"])

    # External validation hook
    X_ext, y_ext = generate_physics_informed_cohort(n_samples=60, random_state=99)
    ext_df = X_ext.copy()
    ext_df["ch4_g_gun"] = y_ext
    ext_metrics = model.evaluate_on_external_data(ext_df, target_col="ch4_g_gun")
    assert ext_metrics["n_ornek"] == 60
    assert ext_metrics["r2"] > 0.85
    assert ext_metrics["kapsama_orani_80_pct"] >= 0.70

    # Missing column & NaN rejection
    with pytest.raises(ValueError, match="eksik zorunlu sütunlar"):
        model.evaluate_on_external_data(ext_df.drop(columns=["ndf_pct"]))
    bad_df = ext_df.copy()
    bad_df.loc[0, "ch4_g_gun"] = float("nan")
    with pytest.raises(ValueError, match="NaN/Inf"):
        model.evaluate_on_external_data(bad_df)


# --- v2.3 Mini Patch Regression Tests ---


def test_v2_3_bolus_sparse_and_short_series_rejected(core_context) -> None:
    constraints = core_context["constraints"]

    with pytest.raises(ValueError, match="en az 6"):
        evaluate_bolus_sara_risk([6.2, 6.1, 6.3, 6.2, 6.0], constraints=constraints)

    with pytest.raises(ValueError, match="60.0"):
        evaluate_bolus_sara_risk(
            [6.2] * 6, sample_interval_minutes=90.0, constraints=constraints
        )

    # Boundary valid: exactly 6 points at 60.0 min interval (6.0 h observation)
    ok_res = evaluate_bolus_sara_risk(
        [6.2] * 6, sample_interval_minutes=60.0, constraints=constraints
    )
    assert ok_res["gozlem_suresi_saat"] == pytest.approx(6.0)
    assert ok_res["risk_seviyesi"] == "DUSUK"


def test_v2_3_ml_external_data_min_rows_and_physiological_bounds() -> None:
    model = get_default_hybrid_model()
    X_ext, y_ext = generate_physics_informed_cohort(n_samples=20, random_state=77)
    ext_df = X_ext.copy()
    ext_df["ch4_g_gun"] = y_ext

    # < 5 rows rejected
    with pytest.raises(ValueError, match="en az 5"):
        model.evaluate_on_external_data(ext_df.iloc[:4])

    # Physiological bounds violations
    cases = [
        ("dmi_kg", 0.0, "dmi_kg"),
        ("mean_rumen_ph", 2.9, "mean_rumen_ph"),
        ("mean_rumen_ph", 8.9, "mean_rumen_ph"),
        ("ndf_pct", -1.0, "ndf_pct"),
        ("ee_pct", 105.0, "ee_pct"),
        ("nisasta_pct", 110.0, "nisasta_pct"),
        ("hp_pct", -2.0, "hp_pct"),
        ("kaba_yem_orani_pct", 101.0, "kaba_yem_orani_pct"),
        ("bw_kg", 0.0, "bw_kg"),
        ("milk_L", -5.0, "milk_L"),
        ("milk_fat_pct", -0.5, "milk_fat_pct"),
        ("ch4_g_gun", 0.0, "ch4_g_gun"),
    ]
    for col, bad_val, pattern in cases:
        mut = ext_df.copy()
        mut.loc[2, col] = bad_val
        with pytest.raises(ValueError, match=pattern):
            model.evaluate_on_external_data(mut)

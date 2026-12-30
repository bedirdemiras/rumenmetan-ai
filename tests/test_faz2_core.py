"""Unit tests for Phase 2 Step 2.1 core ruminant methane optimization engine (v1.2.1)."""

from __future__ import annotations

import copy
import json

import pytest

from src.data_loader import (
    EXPECTED_FEED_COLUMNS,
    EXPECTED_SELECTABLE_ADDITIVE_IDS,
    EXPECTED_VERSION,
    PARENT_PROBIOTIC_GROUP_ID,
    get_selectable_additives,
    load_additives,
    load_constraints,
    load_feeds,
)
from src.methane_engine import (
    AnimalProfile,
    apply_additives,
    calculate_animal_requirements,
    calculate_herd_impact,
    evaluate_additive_herd_scenario,
    evaluate_ration_nutrients,
    predict_enteric_methane,
)
from src.optimizer import evaluate_three_tier_scorecard, optimize_ration

SECTION_4_3_TMR = {
    "Mısır Silajı": 7.60,
    "Yonca Kuru Otu": 3.90,
    "Buğday Samanı": 0.80,
    "Arpa (Tane)": 2.40,
    "Mısır (Tane)": 2.70,
    "Soya Küspesi (%44)": 2.80,
    "Ayçiçeği Küspesi (%30)": 0.90,
    "Buğday Kepeği": 0.80,
    "Pamuk Tohumu Küspesi": 0.50,
    "Kalsiyum Karbonat (Mermer Tozu)": 0.10,
}


@pytest.fixture(scope="module")
def phase1_data():
    return {
        "feeds": load_feeds(),
        "additives": load_additives(),
        "constraints": load_constraints(),
    }


def test_animal_requirements_reference_and_parity() -> None:
    ref_profile = AnimalProfile()
    reqs = calculate_animal_requirements(ref_profile)

    assert reqs["bw075"] == pytest.approx(128.73, abs=0.01)
    assert reqs["milk_kg"] == pytest.approx(30.90, abs=0.01)
    assert reqs["ecm_kg"] == pytest.approx(32.87, abs=0.01)
    assert reqs["fcm4_kg"] == pytest.approx(29.97, abs=0.01)
    assert reqs["nel_maint_mcal"] == pytest.approx(12.87, abs=0.01)
    assert reqs["nel_milk_mcal"] == pytest.approx(22.61, abs=0.01)
    assert reqs["nel_total_mcal"] == pytest.approx(35.49, abs=0.01)
    assert reqs["me_total_mcal"] == pytest.approx(53.77, abs=0.01)
    assert reqs["dmi_nasem_kg"] == pytest.approx(22.88, abs=0.01)

    # Full float precision (not pre-rounded to 2 decimals)
    assert reqs["nel_total_mcal"] != round(reqs["nel_total_mcal"], 2)
    assert reqs["bw075"] != round(reqs["bw075"], 2)

    primipar_reqs = calculate_animal_requirements(AnimalProfile(parity=0))
    assert primipar_reqs["dmi_nasem_kg"] != reqs["dmi_nasem_kg"]
    assert primipar_reqs["dmi_nasem_kg"] == pytest.approx(22.81, abs=0.01)

    with pytest.raises(ValueError):
        AnimalProfile(parity=2)
    with pytest.raises(ValueError):
        AnimalProfile(bcs=0.5)
    with pytest.raises(ValueError):
        AnimalProfile(dim=0)
    with pytest.raises(ValueError):
        AnimalProfile(bw_kg=-10.0)


def test_section_4_3_sample_tmr_and_methane_models(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    constraints = phase1_data["constraints"]
    profile = AnimalProfile()

    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)

    assert stats["dmi_kg"] == pytest.approx(22.50, abs=0.01)
    assert stats["yas_kg"] == pytest.approx(40.31, abs=0.01)
    assert stats["maliyet_tl_gun"] == pytest.approx(351.35, abs=0.02)
    assert stats["maliyet_tl_L_sut"] == pytest.approx(11.71, abs=0.01)
    assert stats["hp_pct"] == pytest.approx(17.07, abs=0.01)
    assert stats["ndf_pct"] == pytest.approx(35.44, abs=0.01)
    assert stats["adf_pct"] == pytest.approx(19.96, abs=0.01)
    assert stats["fndf_pct"] == pytest.approx(25.48, abs=0.01)
    assert stats["pendf_1_18_pct"] == pytest.approx(27.58, abs=0.01)
    assert stats["pendf_8_mm_pct"] == pytest.approx(16.41, abs=0.01)
    assert stats["pendf_kaynak"] == "pef_katsayisindan_tahmini_psps_olcumu_degil"
    assert stats["nisasta_pct"] == pytest.approx(26.01, abs=0.01)
    assert stats["nfc_pct"] == pytest.approx(39.05, abs=0.01)
    assert stats["ee_pct"] == pytest.approx(2.64, abs=0.01)
    assert stats["kul_pct"] == pytest.approx(5.80, abs=0.01)
    assert stats["me_mcal"] == pytest.approx(58.69, abs=0.01)
    assert stats["nel_mcal"] == pytest.approx(38.75, abs=0.01)
    assert stats["gei_mj"] == pytest.approx(420.71, abs=0.02)
    assert stats["ca_pct"] == pytest.approx(0.63, abs=0.005)
    assert stats["p_pct"] == pytest.approx(0.38, abs=0.005)
    assert stats["ca_p_orani"] == pytest.approx(1.64, abs=0.01)

    scorecard = evaluate_three_tier_scorecard(
        stats, constraints, animal_profile=profile, ration_km=SECTION_4_3_TMR
    )
    assert scorecard["tum_sert_kisitlar_gecti"] is True
    assert scorecard["klinik_riskler"]["ca_p_dengesi"]["durum"] == "Dengeli"
    assert "mineral_dengesi" not in scorecard["klinik_riskler"]
    assert (
        scorecard["klinik_riskler"]["sara_riski"]["degerlendirme_tipi"]
        == "rasyon_temelli_on_tarama_klinik_teshis_degil"
    )
    for target_key in ("dmi_kg", "pendf_1_18_pct", "pendf_8_mm_pct", "ca_pct", "p_pct"):
        assert target_key in scorecard["besleme_hedefleri"]
    assert len(scorecard["besleme_hedefleri"]) == 16

    ch4 = predict_enteric_methane(stats, profile)
    niu = ch4["niu_eu_animal_c"]
    assert niu["ch4_g_day"] == pytest.approx(438.5, abs=0.1)
    assert niu["rmspe_pct"] == 14.6
    assert niu["bant_tipi"] == "rmspe_tahmin_bandi_guven_araligi_degil"
    assert niu["alt_sinir_g_day"] == pytest.approx(niu["ch4_g_day"] * 0.854, rel=1e-6)
    assert niu["ust_sinir_g_day"] == pytest.approx(niu["ch4_g_day"] * 1.146, rel=1e-6)

    ipcc = ch4["ipcc_2019_tier2"]
    assert ipcc["ym_pct"] == 6.0
    assert ipcc["ndf_pct"] == pytest.approx(stats["ndf_pct"])
    assert ipcc["de_ge_est_pct"] == pytest.approx(stats["de_ge_est_pct"])
    assert ipcc["uygulanan_ipcc_kosulu"] == "NDF > 35.0% KM ve DE/GE >= 70.0% -> Ym = 6.0%"
    assert ipcc["ch4_g_day"] == pytest.approx(453.6, abs=0.1)
    assert "Ym = %6.0" in ipcc["ym_gerekce"]

    # Check IPCC Ym branching: 5.7% (NDF <= 35, DE/GE >= 70) and 6.3% (DE/GE < 70)
    stats_low_ndf = dict(stats, ndf_pct=33.0, de_ge_est_pct=72.0)
    ipcc_low_ndf = predict_enteric_methane(stats_low_ndf, profile)["ipcc_2019_tier2"]
    assert ipcc_low_ndf["ym_pct"] == 5.7
    assert ipcc_low_ndf["uygulanan_ipcc_kosulu"] == "NDF <= 35.0% KM ve DE/GE >= 70.0% -> Ym = 5.7%"

    stats_low_de = dict(stats, ndf_pct=34.0, de_ge_est_pct=68.0)
    ipcc_low_de = predict_enteric_methane(stats_low_de, profile)["ipcc_2019_tier2"]
    assert ipcc_low_de["ym_pct"] == 6.3
    assert ipcc_low_de["uygulanan_ipcc_kosulu"] == "DE/GE < 70.0% -> Ym = 6.3%"

    nasem = ch4["nasem_2021_eq14_1a"]
    assert nasem["ch4_g_day"] == pytest.approx(509.1, abs=0.2)
    assert nasem["metadata"] == {
        "FA_source": "estimated_from_EE",
        "FA_method": "EE_minus_1.0",
        "FA_confidence": "estimated",
        "ndf_digestibility_assumption_pct": 50.0,
    }


def test_optimizer_pareto_and_safety_margin(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    constraints = phase1_data["constraints"]
    profile = AnimalProfile()
    reqs = calculate_animal_requirements(profile)

    res_cost = optimize_ration(profile, feeds, constraints, alpha=0.0, safety_margin_pct=0.0)
    res_mid = optimize_ration(profile, feeds, constraints, alpha=0.5, safety_margin_pct=0.0)
    res_ch4 = optimize_ration(profile, feeds, constraints, alpha=1.0, safety_margin_pct=0.0)

    assert res_cost["feasible"] is True
    assert res_mid["feasible"] is True
    assert res_ch4["feasible"] is True

    assert res_cost["ration_stats"]["maliyet_tl_gun"] == pytest.approx(301.30, abs=0.05)
    assert res_cost["scorecard"]["tum_sert_kisitlar_gecti"] is True
    assert len(res_cost["scorecard"]["sert_kisitlar"]) == 21  # 16 ration/mineral + 5 feed caps
    assert all(
        row["durum"] == "Geçti" for row in res_cost["scorecard"]["sert_kisitlar"].values()
    )

    cost0 = res_cost["ration_stats"]["maliyet_tl_gun"]
    cost05 = res_mid["ration_stats"]["maliyet_tl_gun"]
    cost1 = res_ch4["ration_stats"]["maliyet_tl_gun"]
    ch4_0 = res_cost["methane"]["niu_eu_animal_c"]["ch4_g_day"]
    ch4_05 = res_mid["methane"]["niu_eu_animal_c"]["ch4_g_day"]
    ch4_1 = res_ch4["methane"]["niu_eu_animal_c"]["ch4_g_day"]

    assert cost0 < cost05 < cost1
    assert ch4_0 > ch4_05 > ch4_1

    # Safety margin = 2.0% must remain feasible and tighten bounds
    res_sm0 = optimize_ration(profile, feeds, constraints, alpha=0.0, safety_margin_pct=2.0)
    res_sm05 = optimize_ration(profile, feeds, constraints, alpha=0.5, safety_margin_pct=2.0)
    assert res_sm0["feasible"] is True
    assert res_sm05["feasible"] is True
    assert res_sm0["scorecard"]["tum_sert_kisitlar_gecti"] is True
    assert res_sm0["applied_bounds"]["nel_mcal"][0] == pytest.approx(
        reqs["nel_total_mcal"] * 1.02
    )
    assert res_sm0["applied_bounds"]["nisasta_pct"][1] == pytest.approx(28.0 * 0.98)
    assert res_sm0["ration_stats"]["maliyet_tl_gun"] > cost0

    # Verify 3-tier clinical risk classification (Düşük / Orta / Yüksek + ca_p_dengesi warning)
    base_stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    low_risk_stats = dict(
        base_stats,
        nisasta_pct=23.0,
        nfc_pct=36.0,
        pendf_8_mm_pct=18.5,
        pendf_1_18_pct=30.0,
        kaba_yem_orani_pct=55.0,
    )
    high_risk_stats = dict(
        base_stats,
        nisasta_pct=29.5,
        nfc_pct=43.0,
        pendf_8_mm_pct=13.0,
        pendf_1_18_pct=20.0,
        kaba_yem_orani_pct=35.0,
        ca_pct=0.45,
        p_pct=0.45,
        ca_p_orani=1.0,
    )
    sc_low = evaluate_three_tier_scorecard(low_risk_stats, constraints, profile)
    sc_mid = evaluate_three_tier_scorecard(base_stats, constraints, profile)
    sc_high = evaluate_three_tier_scorecard(high_risk_stats, constraints, profile)

    assert sc_low["klinik_riskler"]["sara_riski"]["seviye"] == "Düşük"
    assert sc_mid["klinik_riskler"]["sara_riski"]["seviye"] == "Orta"
    assert sc_high["klinik_riskler"]["sara_riski"]["seviye"] == "Yüksek"
    assert sc_high["klinik_riskler"]["ca_p_dengesi"]["durum"] == "Uyarı"
    assert len(sc_high["klinik_riskler"]["ca_p_dengesi"]["uyarilar"]) == 3


def test_additives_regulatory_modes_and_profiles(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    constraints = phase1_data["constraints"]
    profile = AnimalProfile()

    assert feeds.shape == (10, 18)
    assert tuple(feeds.columns) == EXPECTED_FEED_COLUMNS
    assert additives["meta"]["versiyon"] == EXPECTED_VERSION
    assert constraints["meta"]["versiyon"] == EXPECTED_VERSION

    selectable = get_selectable_additives(additives)
    assert tuple(selectable.keys()) == EXPECTED_SELECTABLE_ADDITIVE_IDS
    assert PARENT_PROBIOTIC_GROUP_ID not in selectable
    assert (
        selectable["saccharomyces_cerevisiae_canli_maya"]["ana_grup_kodu"]
        == "probiyotik_canli_maya"
    )
    assert (
        selectable["cok_suslu_bakteriyel_probiyotikler_dfm"]["ana_grup_kodu"]
        == "probiyotik_canli_maya"
    )
    assert selectable["asparagopsis_kirmizi_deniz_yosunu"]["tr_ruhsatli"] is False

    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    # Asparagopsis blocked in TR field mode
    with pytest.raises(ValueError, match="tr_saha"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["asparagopsis_kirmizi_deniz_yosunu"],
            mode="tr_saha",
            additives_data=additives,
        )

    # Asparagopsis allowed in R&D simulation mode with dairy 24.8% & red warnings
    asp = apply_additives(
        base_ch4,
        stats,
        profile,
        ["asparagopsis_kirmizi_deniz_yosunu"],
        mode="arge_simulasyon",
        additives_data=additives,
    )
    assert asp["net_ch4_azalma_pct"] == pytest.approx(24.8)
    assert asp["performans_etkisi"]["dmi_etki_pct"] == pytest.approx(-6.45)
    assert asp["performans_etkisi"]["sut_etki_pct"] == pytest.approx(-4.60)
    assert asp["toplam_katki_maliyeti_tl_gun"] == pytest.approx(58.21)
    assert asp["katki_detaylari"][0]["onayli_toksikolojik_ust_sinir"] is None
    assert len(asp["kirmizi_uyarilar"]) == 3
    joined_red = " ".join(asp["kirmizi_uyarilar"]).lower()
    assert "bromoform" in joined_red
    assert "iyot" in joined_red and "50 mg/kg" in joined_red
    assert "ruhsat" in joined_red

    # Essential oils: daily CH4 production 8.8% (NOT 12.9% yield)
    eo = apply_additives(
        base_ch4, stats, profile, ["esansiyel_yag_karisimlari_eo"], additives_data=additives
    )
    assert eo["net_ch4_azalma_pct"] == pytest.approx(8.8)
    assert eo["toplam_katki_maliyeti_tl_gun"] == pytest.approx(3.09)

    # Live yeast: 0% direct, 3.5% indirect intensity, SARA/pH protective
    yeast = apply_additives(
        base_ch4,
        stats,
        profile,
        ["saccharomyces_cerevisiae_canli_maya"],
        additives_data=additives,
    )
    assert yeast["net_ch4_azalma_pct"] == pytest.approx(0.0)
    assert yeast["dolayli_yogunluk_azalma_pct"] == pytest.approx(3.5)
    assert yeast["sara_ph_koruma"] is True
    assert yeast["toplam_katki_maliyeti_tl_gun"] == pytest.approx(4.33)

    # Bacterial DFM: 8.5% selected in vivo range + Ncho 2024 SMD separate
    dfm = apply_additives(
        base_ch4,
        stats,
        profile,
        ["cok_suslu_bakteriyel_probiyotikler_dfm"],
        additives_data=additives,
    )
    assert dfm["net_ch4_azalma_pct"] == pytest.approx(8.5)
    assert dfm["toplam_katki_maliyeti_tl_gun"] == pytest.approx(5.41)
    dfm_detail = dfm["katki_detaylari"][0]
    assert dfm_detail["kaynak_tipi"] == "secilmis_in_vivo_calisma_araligi_smd_donusumu_degil"
    assert dfm_detail["ncho_2024_cok_suslu_smd"]["ort"] == pytest.approx(-0.36)
    assert dfm_detail["ncho_2024_asetojen_propiyonat_smd"]["ort"] == pytest.approx(-0.71)

    # Tannin cost tiers
    ct_comm = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        tannin_cost_tier="ticari_karisim",
        additives_data=additives,
    )
    ct_pure = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        tannin_cost_tier="saf_ozut",
        additives_data=additives,
    )
    ct_pure_30 = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        tannin_cost_tier="saf_ozut",
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 30.0},
    )
    assert ct_comm["toplam_katki_maliyeti_tl_gun"] is None
    assert ct_comm["katki_detaylari"][0]["gunluk_maliyet_tl"] is None
    assert (
        ct_comm["katki_detaylari"][0]["ticari_karisim_referans_maliyet_tl_gun"]
        == pytest.approx(7.21)
    )
    assert (
        ct_comm["katki_detaylari"][0]["ticari_karisim_referans_doz_urun_g_bas_gun"]
        == pytest.approx(14.5)
    )
    assert ct_pure["toplam_katki_maliyeti_tl_gun"] == pytest.approx(43.525)
    assert ct_pure_30["toplam_katki_maliyeti_tl_gun"] == pytest.approx(87.05)


def test_multi_additive_rules_and_herd_impact(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    # Two additives from the same parent group (probiyotik_canli_maya) rejected
    with pytest.raises(ValueError, match="probiyotik_canli_maya"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            [
                "saccharomyces_cerevisiae_canli_maya",
                "cok_suslu_bakteriyel_probiyotikler_dfm",
            ],
            additives_data=additives,
        )

    # Parent probiotic group directly rejected
    with pytest.raises(ValueError, match=PARENT_PROBIOTIC_GROUP_ID):
        apply_additives(
            base_ch4,
            stats,
            profile,
            [PARENT_PROBIOTIC_GROUP_ID],
            additives_data=additives,
        )

    # Three additives rejected
    with pytest.raises(ValueError, match="en fazla 2"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            [
                "kondanse_tanenler_ct",
                "esansiyel_yag_karisimlari_eo",
                "saccharomyces_cerevisiae_canli_maya",
            ],
            additives_data=additives,
        )

    # Duplicate rejected
    with pytest.raises(ValueError, match="birden fazla kez"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["kondanse_tanenler_ct", "kondanse_tanenler_ct"],
            additives_data=additives,
        )

    # Empty selection allowed
    none_res = apply_additives(base_ch4, stats, profile, [], additives_data=additives)
    assert none_res["net_ch4_azalma_pct"] == 0.0
    assert none_res["yeni_ch4_g_day"] == pytest.approx(base_ch4)
    assert none_res["dogrulama_durumu"] == "katki_secilmedi"

    # Valid pair: CT (11.0%) + EO (8.8%) -> 1 - (1 - 0.11)*(1 - 0.088) = 18.832%
    combo = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct", "esansiyel_yag_karisimlari_eo"],
        additives_data=additives,
    )
    expected_combo_cost = 43.525 + 3.09
    assert combo["net_ch4_azalma_pct"] == pytest.approx(18.832, abs=1e-6)
    assert combo["yeni_ch4_g_day"] == pytest.approx(base_ch4 * (1.0 - 0.18832), rel=1e-6)
    assert (
        combo["dogrulama_durumu"]
        == "senaryo_varsayimi_deneysel_kombinasyon_dogrulamasi_bekler"
    )
    assert combo["toplam_katki_maliyeti_tl_gun"] == pytest.approx(expected_combo_cost)

    # 100-cow herd impact scaling
    herd = calculate_herd_impact(
        base_ch4_g_day=base_ch4,
        mitigated_ch4_g_day=combo["yeni_ch4_g_day"],
        extra_feed_cost_tl_head=0.0,
        additive_cost_tl_head=combo["toplam_katki_maliyeti_tl_gun"],
        herd_size=100,
        days_per_year=365,
        gwp100_ch4=27.2,
    )
    expected_kg = (combo["azaltilan_ch4_g_day"] / 1000.0) * 100 * 365
    expected_tco2e = expected_kg * 27.2 / 1000.0
    expected_annual_cost = expected_combo_cost * 100 * 365
    assert herd["yillik_azaltilan_ch4_kg_suru"] == pytest.approx(expected_kg)
    assert herd["yillik_azaltilan_ton_co2e"] == pytest.approx(expected_tco2e)
    assert herd["gunluk_ek_maliyet_suru_tl"] == pytest.approx(expected_combo_cost * 100)
    assert herd["yillik_ek_maliyet_suru_tl"] == pytest.approx(expected_annual_cost)
    assert herd["basabas_karbon_fiyati_tl_ton_co2e"] == pytest.approx(
        expected_annual_cost / expected_tco2e
    )

    zero_herd = calculate_herd_impact(base_ch4, base_ch4, additive_cost_tl_head=5.0)
    assert zero_herd["yillik_azaltilan_ton_co2e"] == 0.0
    assert zero_herd["basabas_karbon_fiyati_tl_ton_co2e"] is None


# --- v1.2.1 Negative & Boundary Validation Tests ---


def test_load_feeds_strict_validation(tmp_path, phase1_data) -> None:
    base_df = phase1_data["feeds"]

    def write_and_load(mutated_df, filename: str):
        csv_path = tmp_path / filename
        mutated_df.to_csv(csv_path, index=False, encoding="utf-8")
        return load_feeds(csv_path)

    # Negative HP (-5)
    df_neg_hp = base_df.copy()
    df_neg_hp.loc[0, "hp_yuzde_km"] = -5.0
    with pytest.raises(ValueError, match=r"Mısır Silajı.*hp_yuzde_km"):
        write_and_load(df_neg_hp, "neg_hp.csv")

    # ADF > NDF
    df_adf = base_df.copy()
    df_adf.loc[1, "adf_yuzde_km"] = 60.0
    with pytest.raises(ValueError, match=r"Yonca Kuru Otu.*adf_yuzde_km"):
        write_and_load(df_adf, "adf_gt_ndf.csv")

    # NaN feed value
    df_nan = base_df.copy()
    df_nan.loc[3, "me_mcal_kg_km"] = float("nan")
    with pytest.raises(ValueError, match=r"Arpa \(Tane\).*me_mcal_kg_km"):
        write_and_load(df_nan, "nan_val.csv")

    # inf feed value
    df_inf = base_df.copy()
    df_inf.loc[4, "ge_mj_kg_km"] = float("inf")
    with pytest.raises(ValueError, match=r"Mısır \(Tane\).*ge_mj_kg_km"):
        write_and_load(df_inf, "inf_val.csv")

    # Price <= 0
    df_price = base_df.copy()
    df_price.loc[2, "fiyat_tl_kg_yas"] = 0.0
    with pytest.raises(ValueError, match=r"Buğday Samanı.*fiyat_tl_kg_yas"):
        write_and_load(df_price, "bad_price.csv")

    # km_yuzde > 100
    df_km = base_df.copy()
    df_km.loc[0, "km_yuzde"] = 105.0
    with pytest.raises(ValueError, match=r"Mısır Silajı.*km_yuzde"):
        write_and_load(df_km, "bad_km.csv")

    # pef_8_mm > pef_1_18
    df_pef = base_df.copy()
    df_pef.loc[0, "pef_8_mm"] = 0.95
    df_pef.loc[0, "pef_1_18"] = 0.90
    with pytest.raises(ValueError, match=r"Mısır Silajı.*pef_8_mm"):
        write_and_load(df_pef, "bad_pef.csv")


def test_load_constraints_strict_validation(tmp_path, phase1_data) -> None:
    constraints = phase1_data["constraints"]
    assert constraints["rasyon_kisitlari"]["nfc_yuzde_km"]["sert_kisit"] is True

    # Missing required key in rasyon_kisitlari
    missing_key = copy.deepcopy(constraints)
    del missing_key["rasyon_kisitlari"]["nfc_yuzde_km"]["sara_kirilma_esigi"]
    p_missing = tmp_path / "missing_key.json"
    p_missing.write_text(json.dumps(missing_key), encoding="utf-8")
    with pytest.raises(ValueError, match="sara_kirilma_esigi"):
        load_constraints(p_missing)

    # min > maks violation
    bad_range = copy.deepcopy(constraints)
    bad_range["makro_ve_iz_mineral_sinirlari"]["kalsiyum_ca_yuzde_km"]["min"] = 0.80
    p_range = tmp_path / "bad_range.json"
    p_range.write_text(json.dumps(bad_range), encoding="utf-8")
    with pytest.raises(ValueError, match="kalsiyum_ca_yuzde_km"):
        load_constraints(p_range)


def test_animal_profile_and_zero_milk_safety(phase1_data) -> None:
    feeds = phase1_data["feeds"]

    with pytest.raises(ValueError, match="bw_kg"):
        AnimalProfile(bw_kg=float("nan"))
    with pytest.raises(ValueError, match="milk_L"):
        AnimalProfile(milk_L=float("inf"))
    with pytest.raises(ValueError, match="parity"):
        AnimalProfile(parity=2)
    with pytest.raises(ValueError, match="dim"):
        AnimalProfile(dim=10.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="milk_fat_pct"):
        AnimalProfile(milk_fat_pct=0.0)

    # milk_L == 0 must not raise ZeroDivisionError and must return None for TL/L
    zero_milk_stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=0.0)
    assert zero_milk_stats["maliyet_tl_L_sut"] is None
    assert zero_milk_stats["maliyet_tl_gun"] == pytest.approx(351.35, abs=0.02)
    assert zero_milk_stats["pendf_kaynak"] == "pef_katsayisindan_tahmini_psps_olcumu_degil"


def test_additive_custom_dose_and_herd_economics(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    # Valid custom doses accepted and reported
    valid_ct = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 20.0},
    )
    assert valid_ct["katki_detaylari"][0]["uygulanan_doz"] == pytest.approx(20.0)
    assert valid_ct["katki_detaylari"][0]["doz_ust_esik"] == pytest.approx(30.0)
    assert valid_ct["katki_detaylari"][0]["doz_sinifi"] == "onerilen_aralik"

    # Negative dose rejected
    with pytest.raises(ValueError, match="negatif doz"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["kondanse_tanenler_ct"],
            additives_data=additives,
            custom_doses={"kondanse_tanenler_ct": -1.0},
        )

    # Upper threshold exceeded rejected for every additive group (CT is mode-dependent)
    with pytest.raises(ValueError, match="30.0"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["kondanse_tanenler_ct"],
            mode="tr_saha",
            additives_data=additives,
            custom_doses={"kondanse_tanenler_ct": 60.0},
        )
    with pytest.raises(ValueError, match="55.0"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["kondanse_tanenler_ct"],
            mode="arge_simulasyon",
            additives_data=additives,
            custom_doses={"kondanse_tanenler_ct": 60.0},
        )
    with pytest.raises(ValueError, match="400.0"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["esansiyel_yag_karisimlari_eo"],
            additives_data=additives,
            custom_doses={"esansiyel_yag_karisimlari_eo": 450.0},
        )
    with pytest.raises(ValueError, match="25.0"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["asparagopsis_kirmizi_deniz_yosunu"],
            mode="arge_simulasyon",
            additives_data=additives,
            custom_doses={"asparagopsis_kirmizi_deniz_yosunu": 35.0},
        )
    with pytest.raises(ValueError, match="10.0"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["saccharomyces_cerevisiae_canli_maya"],
            additives_data=additives,
            custom_doses={"saccharomyces_cerevisiae_canli_maya": 10.1},
        )

    # calculate_herd_impact rejects negative/NaN/inf methane and costs
    with pytest.raises(ValueError, match="base_ch4_g_day"):
        calculate_herd_impact(-10.0, 300.0)
    with pytest.raises(ValueError, match="mitigated_ch4_g_day"):
        calculate_herd_impact(400.0, float("nan"))
    with pytest.raises(ValueError, match="additive_cost_tl_head"):
        calculate_herd_impact(400.0, 300.0, additive_cost_tl_head=float("inf"))
    with pytest.raises(ValueError, match="extra_feed_cost_tl_head"):
        calculate_herd_impact(400.0, 300.0, extra_feed_cost_tl_head=-2.0)

    # Asparagopsis net economic impact: DMI savings + additive cost + milk revenue loss
    base_feed = float(stats["maliyet_tl_gun"])
    mitigated_ch4 = base_ch4 * (1.0 - 0.248)
    asp_herd = calculate_herd_impact(
        base_ch4_g_day=base_ch4,
        mitigated_ch4_g_day=mitigated_ch4,
        extra_feed_cost_tl_head=0.0,
        additive_cost_tl_head=58.21,
        herd_size=100,
        days_per_year=365,
        gwp100_ch4=27.2,
        milk_loss_pct=4.60,
        base_milk_L_day=30.0,
        milk_price_tl_L=17.5,
        dmi_change_pct=-6.45,
        base_feed_cost_tl_head=base_feed,
    )
    expected_dmi_effect = base_feed * (-0.0645)
    expected_milk_loss_L = 30.0 * 0.046
    expected_milk_loss_tl = expected_milk_loss_L * 17.5
    expected_net_head = 58.21 + expected_dmi_effect + expected_milk_loss_tl

    assert asp_herd["gunluk_dmi_yem_etkisi_bas_tl"] == pytest.approx(expected_dmi_effect)
    assert asp_herd["gunluk_sut_kaybi_L_bas"] == pytest.approx(expected_milk_loss_L)
    assert asp_herd["gunluk_sut_gelir_kaybi_bas_tl"] == pytest.approx(expected_milk_loss_tl)
    assert asp_herd["gunluk_net_ekonomik_maliyet_bas_tl"] == pytest.approx(expected_net_head)
    assert asp_herd["yillik_net_ekonomik_maliyet_suru_tl"] == pytest.approx(
        expected_net_head * 100 * 365
    )
    assert asp_herd["net_basabas_karbon_fiyati_tl_ton_co2e"] == pytest.approx(
        (expected_net_head * 100 * 365) / asp_herd["yillik_azaltilan_ton_co2e"]
    )


def test_optimizer_infeasible_and_invalid_params(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    constraints = phase1_data["constraints"]
    profile = AnimalProfile()

    with pytest.raises(ValueError, match="alpha"):
        optimize_ration(profile, feeds, constraints, alpha=-0.1)
    with pytest.raises(ValueError, match="alpha"):
        optimize_ration(profile, feeds, constraints, alpha=1.2)
    with pytest.raises(ValueError, match="alpha"):
        optimize_ration(profile, feeds, constraints, alpha=float("nan"))
    with pytest.raises(ValueError, match="safety_margin_pct"):
        optimize_ration(profile, feeds, constraints, safety_margin_pct=-1.0)

    # Infeasible LP via extreme safety margin (e.g., 50%) returns clear Turkish message
    infeas = optimize_ration(profile, feeds, constraints, alpha=0.0, safety_margin_pct=50.0)
    assert infeas["feasible"] is False
    assert "Uygun (feasible) rasyon çözümü bulunamadı" in infeas["message"]
    assert infeas["solver_message"]
    assert infeas["ration_stats"] is None
    assert infeas["scorecard"] is None


# --- v1.2.2 Regression Tests ---


def test_custom_dose_unselected_zero_and_missing_refs(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    # Unselected additive in custom_doses raises ValueError
    with pytest.raises(ValueError, match="seçilmemiş katkı"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["kondanse_tanenler_ct"],
            additives_data=additives,
            custom_doses={"esansiyel_yag_karisimlari_eo": 45.0},
        )

    # Zero dose for CT -> 0% CH4 reduction and 0 TL cost
    zero_ct = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 0.0},
    )
    assert zero_ct["net_ch4_azalma_pct"] == 0.0
    assert zero_ct["yeni_ch4_g_day"] == pytest.approx(base_ch4)
    assert zero_ct["toplam_katki_maliyeti_tl_gun"] == 0.0
    assert zero_ct["katki_detaylari"][0]["doz_etki_modeli"] == "meta_analiz_bant_senaryo_interpolasyonu"

    # Zero dose for Asparagopsis -> 0% CH4, 0 TL cost, and 0 performance penalty
    zero_asp = apply_additives(
        base_ch4,
        stats,
        profile,
        ["asparagopsis_kirmizi_deniz_yosunu"],
        mode="arge_simulasyon",
        additives_data=additives,
        custom_doses={"asparagopsis_kirmizi_deniz_yosunu": 0.0},
    )
    assert zero_asp["net_ch4_azalma_pct"] == 0.0
    assert zero_asp["toplam_katki_maliyeti_tl_gun"] == 0.0
    assert zero_asp["performans_etkisi"]["dmi_etki_pct"] == 0.0
    assert zero_asp["performans_etkisi"]["sut_etki_pct"] == 0.0

    # Live yeast model label and zero direct CH4 at any valid dose
    yeast = apply_additives(
        base_ch4,
        stats,
        profile,
        ["saccharomyces_cerevisiae_canli_maya"],
        additives_data=additives,
        custom_doses={"saccharomyces_cerevisiae_canli_maya": 10.0},
    )
    assert yeast["net_ch4_azalma_pct"] == 0.0
    assert yeast["katki_detaylari"][0]["doz_etki_modeli"] == "dogrudan_metan_etkisi_yok"
    assert yeast["toplam_katki_maliyeti_tl_gun"] == pytest.approx(4.33 * (10.0 / 5.0))

    # Zero dose for live yeast disables indirect intensity & SARA protection
    zero_yeast = apply_additives(
        base_ch4,
        stats,
        profile,
        ["saccharomyces_cerevisiae_canli_maya"],
        additives_data=additives,
        custom_doses={"saccharomyces_cerevisiae_canli_maya": 0.0},
    )
    assert zero_yeast["dolayli_yogunluk_azalma_pct"] == 0.0
    assert zero_yeast["sara_ph_koruma"] is False
    assert zero_yeast["toplam_katki_maliyeti_tl_gun"] == 0.0

    # Missing reference doses -> None (no fabricated numbers) + etki_verisi_yetersiz
    mutated_additives = copy.deepcopy(additives)
    for item in mutated_additives["katki_maddeleri"]:
        if item["id"] == "kondanse_tanenler_ct":
            del item["onerilen_dozaj"]["optimal"]
            del item["onerilen_dozaj"]["maks"]
            del item["maliyet_parametreleri"]["referans_kayitlari"]["saf_ozut"]["referans_doz"]
            break

    missing_res = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        additives_data=mutated_additives,
        custom_doses={"kondanse_tanenler_ct": 15.0},
    )
    assert missing_res["net_ch4_azalma_pct"] is None
    assert missing_res["yeni_ch4_g_day"] is None
    assert missing_res["toplam_katki_maliyeti_tl_gun"] is None
    assert missing_res["katki_detaylari"][0]["doz_etki_modeli"] == "etki_verisi_yetersiz"
    assert any("maliyet hesaplanmadı" in msg for msg in missing_res["uyarilar"])
    assert any("CH4 azaltımı hesaplanmadı" in msg for msg in missing_res["uyarilar"])


def test_ct_dose_interpolation_and_cost_scaling(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    r10 = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 10.0},
    )
    r15 = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 15.0},
    )
    r20 = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 20.0},
    )

    # CT dose refs: min=10 (4.0%), optimal=15 (11.0%), max=30 (22.0%); default saf_ozut ref=87.05 @ 30 g/kg KM
    expected_ch4_20 = 11.0 + ((20.0 - 15.0) / (30.0 - 15.0)) * (22.0 - 11.0)
    assert r10["net_ch4_azalma_pct"] == pytest.approx(4.0)
    assert r15["net_ch4_azalma_pct"] == pytest.approx(11.0)
    assert r20["net_ch4_azalma_pct"] == pytest.approx(expected_ch4_20)

    assert r10["toplam_katki_maliyeti_tl_gun"] == pytest.approx(87.05 * (10.0 / 30.0))
    assert r15["toplam_katki_maliyeti_tl_gun"] == pytest.approx(43.525)
    assert r20["toplam_katki_maliyeti_tl_gun"] == pytest.approx(87.05 * (20.0 / 30.0))

    assert r10["net_ch4_azalma_pct"] < r15["net_ch4_azalma_pct"] < r20["net_ch4_azalma_pct"]
    assert (
        r10["toplam_katki_maliyeti_tl_gun"]
        < r15["toplam_katki_maliyeti_tl_gun"]
        < r20["toplam_katki_maliyeti_tl_gun"]
    )
    for res in (r10, r15, r20):
        assert (
            res["katki_detaylari"][0]["doz_etki_modeli"]
            == "meta_analiz_bant_senaryo_interpolasyonu"
        )


def test_evaluate_additive_herd_scenario_bridge(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5
    base_feed_cost = float(stats["maliyet_tl_gun"])

    # Asparagopsis scenario: DMI -6.45% savings + milk -4.60% loss (+24.15 TL/head/day)
    asp_scen = evaluate_additive_herd_scenario(
        base_ch4_g_day=base_ch4,
        ration_stats=stats,
        animal_profile=profile,
        selected_ids=["asparagopsis_kirmizi_deniz_yosunu"],
        mode="arge_simulasyon",
        herd_size=100,
        milk_price_tl_L=17.5,
        additives_data=additives,
    )
    asp_add = asp_scen["katki_sonucu"]
    asp_herd = asp_scen["suru_ekonomisi"]
    assert asp_add["net_ch4_azalma_pct"] == pytest.approx(24.8)
    assert asp_herd is not None
    expected_dmi_saving = base_feed_cost * (-0.0645)
    expected_milk_loss_tl = 30.0 * 0.046 * 17.5
    expected_net_head = 58.21 + expected_dmi_saving + expected_milk_loss_tl
    assert asp_herd["gunluk_dmi_yem_etkisi_bas_tl"] == pytest.approx(expected_dmi_saving)
    assert asp_herd["gunluk_sut_gelir_kaybi_bas_tl"] == pytest.approx(expected_milk_loss_tl)
    assert asp_herd["gunluk_net_ekonomik_maliyet_bas_tl"] == pytest.approx(expected_net_head)
    assert asp_herd["yillik_net_ekonomik_maliyet_suru_tl"] == pytest.approx(
        expected_net_head * 100 * 365
    )

    # CT + EO scenario: 18.832% CH4 reduction + EO +3.6% milk revenue gain (-18.90 TL/head/day)
    combo_scen = evaluate_additive_herd_scenario(
        base_ch4_g_day=base_ch4,
        ration_stats=stats,
        animal_profile=profile,
        selected_ids=["kondanse_tanenler_ct", "esansiyel_yag_karisimlari_eo"],
        mode="tr_saha",
        tannin_cost_tier="saf_ozut",
        herd_size=100,
        milk_price_tl_L=17.5,
        additives_data=additives,
    )
    combo_add = combo_scen["katki_sonucu"]
    combo_herd = combo_scen["suru_ekonomisi"]
    assert combo_add["net_ch4_azalma_pct"] == pytest.approx(18.832, abs=1e-6)
    assert combo_herd is not None
    expected_eo_milk_gain = -30.0 * 0.036 * 17.5
    assert combo_herd["gunluk_sut_gelir_kaybi_bas_tl"] == pytest.approx(expected_eo_milk_gain)
    assert combo_herd["gunluk_net_ekonomik_maliyet_bas_tl"] == pytest.approx(
        43.525 + 3.09 + expected_eo_milk_gain
    )


def test_deep_validation_nel_nfc_and_sara_thresholds(tmp_path, phase1_data) -> None:
    base_df = phase1_data["feeds"]
    constraints = phase1_data["constraints"]

    def write_and_load(mutated_df, filename: str):
        csv_path = tmp_path / filename
        mutated_df.to_csv(csv_path, index=False, encoding="utf-8")
        return load_feeds(csv_path)

    # NEL > ME
    df_nel = base_df.copy()
    df_nel.loc[0, "nel_mcal_kg_km"] = 3.00
    with pytest.raises(ValueError, match=r"Mısır Silajı.*nel_mcal_kg_km"):
        write_and_load(df_nel, "nel_gt_me.csv")

    # ME * 4.184 > GE + 0.1
    df_me_ge = base_df.copy()
    df_me_ge.loc[0, "me_mcal_kg_km"] = 5.00
    with pytest.raises(ValueError, match=r"Mısır Silajı.*me_mcal_kg_km"):
        write_and_load(df_me_ge, "me_gt_ge.csv")

    # Non-mineral NFC mismatch > 0.5
    df_nfc = base_df.copy()
    df_nfc.loc[0, "nfc_yuzde_km"] = float(df_nfc.loc[0, "nfc_yuzde_km"]) + 1.0
    with pytest.raises(ValueError, match=r"Mısır Silajı.*nfc_yuzde_km"):
        write_and_load(df_nfc, "bad_nfc.csv")

    # Missing sara_asidoz_klinik_esikleri.plaizier_2008.rumen_ph_esigi
    bad_sara = copy.deepcopy(constraints)
    del bad_sara["sara_asidoz_klinik_esikleri"]["plaizier_2008"]["rumen_ph_esigi"]
    p_sara = tmp_path / "missing_sara.json"
    p_sara.write_text(json.dumps(bad_sara), encoding="utf-8")
    with pytest.raises(ValueError, match="rumen_ph_esigi"):
        load_constraints(p_sara)

    # Out-of-range pH threshold
    bad_ph = copy.deepcopy(constraints)
    bad_ph["sara_asidoz_klinik_esikleri"]["zebeli_2008_2012"]["rumen_ph_esigi"] = 15.0
    p_ph = tmp_path / "bad_ph.json"
    p_ph.write_text(json.dumps(bad_ph), encoding="utf-8")
    with pytest.raises(ValueError, match="rumen_ph_esigi"):
        load_constraints(p_ph)


def test_optimizer_dynamic_sert_kisit_relaxation(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    base_constraints = phase1_data["constraints"]
    profile = AnimalProfile()

    baseline = optimize_ration(profile, feeds, base_constraints, alpha=0.0)
    assert baseline["feasible"] is True
    assert baseline["esnetilen_kisitlar"] == []
    assert baseline["ration_stats"]["hp_pct"] >= 16.0 - 1e-6

    relaxed_constraints = copy.deepcopy(base_constraints)
    relaxed_constraints["rasyon_kisitlari"]["ham_protein_hp_yuzde_km"]["sert_kisit"] = False

    relaxed = optimize_ration(profile, feeds, relaxed_constraints, alpha=0.0)
    assert relaxed["feasible"] is True
    assert relaxed["esnetilen_kisitlar"] == ["hp_pct"]
    assert relaxed["ration_stats"]["hp_pct"] < 16.0
    assert relaxed["ration_stats"]["maliyet_tl_gun"] < baseline["ration_stats"]["maliyet_tl_gun"]
    assert relaxed["scorecard"]["sert_kisitlar"]["hp_pct"]["sert_kisit"] is False
    assert relaxed["scorecard"]["sert_kisitlar"]["hp_pct"]["durum"] == "Esnetildi"
    assert relaxed["scorecard"]["tum_sert_kisitlar_gecti"] is True


# --- v1.2.3 Regression Tests ---


def test_v1_2_3_tannin_saf_ozut_reference_dose_and_metadata(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    pure_30 = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        tannin_cost_tier="saf_ozut",
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 30.0},
    )
    pure_15 = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        tannin_cost_tier="saf_ozut",
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 15.0},
    )
    comm_15 = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        tannin_cost_tier="ticari_karisim",
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 15.0},
    )
    comm_30 = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        tannin_cost_tier="ticari_karisim",
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 30.0},
    )

    assert pure_30["toplam_katki_maliyeti_tl_gun"] == pytest.approx(87.05)
    assert pure_15["toplam_katki_maliyeti_tl_gun"] == pytest.approx(43.525)
    assert comm_15["toplam_katki_maliyeti_tl_gun"] is None
    assert comm_30["toplam_katki_maliyeti_tl_gun"] is None
    assert comm_15["katki_detaylari"][0]["gunluk_maliyet_tl"] is None
    assert comm_30["katki_detaylari"][0]["gunluk_maliyet_tl"] is None

    assert pure_30["katki_detaylari"][0]["referans_doz"] == pytest.approx(30.0)
    assert pure_30["katki_detaylari"][0]["referans_maliyet_tl"] == pytest.approx(87.05)
    assert pure_15["katki_detaylari"][0]["referans_doz"] == pytest.approx(30.0)
    assert pure_15["katki_detaylari"][0]["referans_maliyet_tl"] == pytest.approx(87.05)
    assert comm_15["katki_detaylari"][0]["referans_doz"] == pytest.approx(14.5)
    assert comm_15["katki_detaylari"][0]["referans_maliyet_tl"] == pytest.approx(7.21)
    assert (
        comm_15["katki_detaylari"][0]["ticari_karisim_referans_doz_urun_g_bas_gun"]
        == pytest.approx(14.5)
    )
    assert (
        comm_15["katki_detaylari"][0]["ticari_karisim_referans_maliyet_tl_gun"]
        == pytest.approx(7.21)
    )
    assert comm_15["katki_detaylari"][0]["aktif_madde_orani_referans"] is None
    assert comm_30["katki_detaylari"][0]["referans_doz"] == pytest.approx(14.5)
    assert comm_30["katki_detaylari"][0]["referans_maliyet_tl"] == pytest.approx(7.21)
    assert (
        comm_30["katki_detaylari"][0]["ticari_karisim_referans_doz_urun_g_bas_gun"]
        == pytest.approx(14.5)
    )
    assert (
        comm_30["katki_detaylari"][0]["ticari_karisim_referans_maliyet_tl_gun"]
        == pytest.approx(7.21)
    )
    assert comm_30["katki_detaylari"][0]["aktif_madde_orani_referans"] is None


def test_v1_2_3_asparagopsis_dairy_subgroup_plateau(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    for dose, expected_pct in (
        (0.0, 0.0),
        (5.0, 10.25),
        (10.0, 20.5),
        (14.7, 24.8),
    ):
        res = apply_additives(
            base_ch4,
            stats,
            profile,
            ["asparagopsis_kirmizi_deniz_yosunu"],
            mode="arge_simulasyon",
            additives_data=additives,
            custom_doses={"asparagopsis_kirmizi_deniz_yosunu": dose},
        )
        assert res["net_ch4_azalma_pct"] == pytest.approx(expected_pct)
        if dose == 0.0:
            assert res["performans_etkisi"]["dmi_etki_pct"] == 0.0
            assert res["performans_etkisi"]["sut_etki_pct"] == 0.0

    for high_dose in (20.0, 25.0):
        res = apply_additives(
            base_ch4,
            stats,
            profile,
            ["asparagopsis_kirmizi_deniz_yosunu"],
            mode="arge_simulasyon",
            additives_data=additives,
            custom_doses={"asparagopsis_kirmizi_deniz_yosunu": high_dose},
        )
        assert res["net_ch4_azalma_pct"] == pytest.approx(24.8)
        assert (
            res["katki_detaylari"][0]["doz_etki_modeli"]
            == "sut_alt_grubu_referans_sabit_ust_doz_verisi_yetersiz"
        )
        joined_warnings = " ".join(res["uyarilar"]).lower()
        assert "63.0" in joined_warnings
        assert "besi" in joined_warnings

    for invalid_dose in (25.1, 30.0):
        with pytest.raises(ValueError, match="25.0"):
            apply_additives(
                base_ch4,
                stats,
                profile,
                ["asparagopsis_kirmizi_deniz_yosunu"],
                mode="arge_simulasyon",
                additives_data=additives,
                custom_doses={"asparagopsis_kirmizi_deniz_yosunu": invalid_dose},
            )


def test_v1_2_3_eo_daily_production_plateau_and_yield_separation(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    eo_meta = next(
        item
        for item in additives["katki_maddeleri"]
        if item["id"] == "esansiyel_yag_karisimlari_eo"
    )
    assert eo_meta["ch4_azalma_yuzde"]["uretim_gunluk_min_ort_maks"]["maks"] == pytest.approx(8.8)
    assert eo_meta["ch4_azalma_yuzde"]["verim_g_kg_dmi_min_ort_maks"]["maks"] == pytest.approx(12.9)

    for dose, expected_pct in (
        (0.0, 0.0),
        (20.0, 2.5),
        (40.0, 5.0),
        (42.5, 6.9),
        (45.0, 8.8),
        (100.0, 8.8),
        (250.0, 8.8),
        (400.0, 8.8),
    ):
        res = apply_additives(
            base_ch4,
            stats,
            profile,
            ["esansiyel_yag_karisimlari_eo"],
            additives_data=additives,
            custom_doses={"esansiyel_yag_karisimlari_eo": dose},
        )
        assert res["net_ch4_azalma_pct"] == pytest.approx(expected_pct)
        detail = res["katki_detaylari"][0]
        assert detail["verim_g_kg_dmi_referans_pct"] == pytest.approx(12.9)


def test_v1_2_3_partial_herd_economics_when_methane_is_none(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5
    base_feed = float(stats["maliyet_tl_gun"])

    expected_dmi_effect = base_feed * (-0.0645)
    expected_milk_loss_tl = 30.0 * 0.046 * 17.5
    expected_net_head = 58.21 + expected_dmi_effect + expected_milk_loss_tl

    # Direct call with mitigated_ch4_g_day=None
    direct = calculate_herd_impact(
        base_ch4_g_day=base_ch4,
        mitigated_ch4_g_day=None,
        extra_feed_cost_tl_head=0.0,
        additive_cost_tl_head=58.21,
        herd_size=100,
        days_per_year=365,
        milk_loss_pct=4.60,
        base_milk_L_day=30.0,
        milk_price_tl_L=17.5,
        dmi_change_pct=-6.45,
        base_feed_cost_tl_head=base_feed,
    )
    assert direct["azaltilan_ch4_g_bas_gun"] is None
    assert direct["yillik_azaltilan_ch4_kg_suru"] is None
    assert direct["yillik_azaltilan_ton_co2e"] is None
    assert direct["basabas_karbon_fiyati_tl_ton_co2e"] is None
    assert direct["net_basabas_karbon_fiyati_tl_ton_co2e"] is None
    assert direct["gunluk_ek_maliyet_bas_tl"] == pytest.approx(58.21)
    assert direct["gunluk_dmi_yem_etkisi_bas_tl"] == pytest.approx(expected_dmi_effect)
    assert direct["gunluk_sut_gelir_kaybi_bas_tl"] == pytest.approx(expected_milk_loss_tl)
    assert direct["gunluk_net_ekonomik_maliyet_bas_tl"] == pytest.approx(expected_net_head)
    assert direct["yillik_net_ekonomik_maliyet_suru_tl"] == pytest.approx(
        expected_net_head * 100 * 365
    )
    assert any(
        "metan_etkisi_bilinmiyor_kismi_ekonomi_hesaplandi" in w for w in direct["uyarilar"]
    )

    # Bridge call when additive CH4 reference is missing (yeni_ch4_g_day=None, cost still known)
    mutated = copy.deepcopy(additives)
    for item in mutated["katki_maddeleri"]:
        if item["id"] == "asparagopsis_kirmizi_deniz_yosunu":
            del item["ch4_azalma_yuzde"]["sut_varsayilan_model_degeri"]
            break

    scen = evaluate_additive_herd_scenario(
        base_ch4_g_day=base_ch4,
        ration_stats=stats,
        animal_profile=profile,
        selected_ids=["asparagopsis_kirmizi_deniz_yosunu"],
        mode="arge_simulasyon",
        herd_size=100,
        milk_price_tl_L=17.5,
        additives_data=mutated,
    )
    assert scen["katki_sonucu"]["yeni_ch4_g_day"] is None
    herd = scen["suru_ekonomisi"]
    assert herd is not None
    assert herd["yillik_azaltilan_ch4_kg_suru"] is None
    assert herd["yillik_azaltilan_ton_co2e"] is None
    assert herd["net_basabas_karbon_fiyati_tl_ton_co2e"] is None
    assert herd["gunluk_ek_maliyet_bas_tl"] == pytest.approx(58.21)
    assert herd["yillik_net_ekonomik_maliyet_suru_tl"] == pytest.approx(
        expected_net_head * 100 * 365
    )
    assert any(
        "metan_etkisi_bilinmiyor_kismi_ekonomi_hesaplandi" in w for w in herd["uyarilar"]
    )


# --- v1.2.4 Regression Tests ---


def test_v1_2_4_live_yeast_gram_cfu_upper_limit(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    yeast_max = apply_additives(
        base_ch4,
        stats,
        profile,
        ["saccharomyces_cerevisiae_canli_maya"],
        additives_data=additives,
        custom_doses={"saccharomyces_cerevisiae_canli_maya": 10.0},
    )
    detail = yeast_max["katki_detaylari"][0]
    assert detail["uygulanan_doz"] == pytest.approx(10.0)
    assert detail["uygulanan_doz_birimi"] == "g/baş/gün"
    assert detail["tahmini_cfu_bas_gun"] == pytest.approx(1.0e11)
    assert detail["doz_ust_esik_g_bas_gun"] == pytest.approx(10.0)
    assert detail["doz_ust_esik"] == pytest.approx(10.0)

    for invalid_dose in (10.1, 50.0):
        with pytest.raises(ValueError, match="10.0"):
            apply_additives(
                base_ch4,
                stats,
                profile,
                ["saccharomyces_cerevisiae_canli_maya"],
                additives_data=additives,
                custom_doses={"saccharomyces_cerevisiae_canli_maya": invalid_dose},
            )


def test_v1_2_4_km_based_additive_cost_scales_with_dmi(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    base_stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    for dmi_val in (18.0, 27.0):
        scale = dmi_val / 22.5
        scaled_stats = dict(base_stats, dmi_kg=dmi_val)

        # KM-based: CT and EO scale with dmi_kg / 22.5
        ct_res = apply_additives(
            base_ch4,
            scaled_stats,
            profile,
            ["kondanse_tanenler_ct"],
            additives_data=additives,
        )
        ct_det = ct_res["katki_detaylari"][0]
        assert ct_res["toplam_katki_maliyeti_tl_gun"] == pytest.approx(43.525 * scale)
        assert ct_det["doz_bazi"] == "kg_km"
        assert ct_det["maliyet_dmi_carpani"] == pytest.approx(scale)
        assert ct_det["maliyet_bazi"] == "aktif_ct_saf_ozut_22_5_kg_dmi_olcekli"
        assert ct_det["aktif_madde_orani_referans"] == pytest.approx(1.0)

        eo_res = apply_additives(
            base_ch4,
            scaled_stats,
            profile,
            ["esansiyel_yag_karisimlari_eo"],
            additives_data=additives,
        )
        eo_det = eo_res["katki_detaylari"][0]
        assert eo_res["toplam_katki_maliyeti_tl_gun"] == pytest.approx(3.09 * scale)
        assert eo_det["doz_bazi"] == "kg_km"
        assert eo_det["maliyet_dmi_carpani"] == pytest.approx(scale)
        assert eo_det["maliyet_bazi"] == "referans_aktif_madde_veya_urun_22_5_kg_dmi_olcekli"

        asp_res = apply_additives(
            base_ch4,
            scaled_stats,
            profile,
            ["asparagopsis_kirmizi_deniz_yosunu"],
            mode="arge_simulasyon",
            additives_data=additives,
        )
        asp_det = asp_res["katki_detaylari"][0]
        assert asp_res["toplam_katki_maliyeti_tl_gun"] == pytest.approx(58.21 * scale)
        assert asp_det["doz_bazi"] == "kg_km"
        assert asp_det["maliyet_dmi_carpani"] == pytest.approx(scale)

        # Head/day-based: Live yeast and DFM remain constant
        yeast_res = apply_additives(
            base_ch4,
            scaled_stats,
            profile,
            ["saccharomyces_cerevisiae_canli_maya"],
            additives_data=additives,
        )
        yeast_det = yeast_res["katki_detaylari"][0]
        assert yeast_res["toplam_katki_maliyeti_tl_gun"] == pytest.approx(4.33)
        assert yeast_det["doz_bazi"] == "bas_gun"
        assert yeast_det["maliyet_dmi_carpani"] == pytest.approx(1.0)
        assert yeast_det["maliyet_bazi"] == "bas_gun_referans_dmi_bagimsiz"

        dfm_res = apply_additives(
            base_ch4,
            scaled_stats,
            profile,
            ["cok_suslu_bakteriyel_probiyotikler_dfm"],
            additives_data=additives,
        )
        dfm_det = dfm_res["katki_detaylari"][0]
        assert dfm_res["toplam_katki_maliyeti_tl_gun"] == pytest.approx(5.41)
        assert dfm_det["doz_bazi"] == "bas_gun"
        assert dfm_det["maliyet_dmi_carpani"] == pytest.approx(1.0)
        assert dfm_det["maliyet_bazi"] == "bas_gun_referans_dmi_bagimsiz"


def test_v1_2_4_scenario_interpolation_transparency_label(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5
    expected_note = (
        "Meta-analiz alt-orta-üst bandı üzerinden senaryo interpolasyonudur; "
        "tekil klinik doz-cevap eğrisi değildir."
    )

    for aid, mode, dose in (
        ("kondanse_tanenler_ct", "tr_saha", 15.0),
        ("esansiyel_yag_karisimlari_eo", "tr_saha", 45.0),
        ("asparagopsis_kirmizi_deniz_yosunu", "arge_simulasyon", 14.7),
    ):
        res = apply_additives(
            base_ch4,
            stats,
            profile,
            [aid],
            mode=mode,
            additives_data=additives,
            custom_doses={aid: dose},
        )
        detail = res["katki_detaylari"][0]
        assert detail["doz_etki_modeli"] == "meta_analiz_bant_senaryo_interpolasyonu"
        assert detail["doz_etki_notu"] == expected_note

    # Non-interpolated models must NOT carry doz_etki_notu
    yeast = apply_additives(
        base_ch4,
        stats,
        profile,
        ["saccharomyces_cerevisiae_canli_maya"],
        additives_data=additives,
    )
    assert yeast["katki_detaylari"][0]["doz_etki_modeli"] == "dogrudan_metan_etkisi_yok"
    assert "doz_etki_notu" not in yeast["katki_detaylari"][0]

    asp_high = apply_additives(
        base_ch4,
        stats,
        profile,
        ["asparagopsis_kirmizi_deniz_yosunu"],
        mode="arge_simulasyon",
        additives_data=additives,
        custom_doses={"asparagopsis_kirmizi_deniz_yosunu": 20.0},
    )
    assert (
        asp_high["katki_detaylari"][0]["doz_etki_modeli"]
        == "sut_alt_grubu_referans_sabit_ust_doz_verisi_yetersiz"
    )
    assert "doz_etki_notu" not in asp_high["katki_detaylari"][0]


# --- v1.2.5 Regression Tests ---


def test_v1_2_5_ct_cost_provenance_and_ticari_karisim_no_false_scaling(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats_22_5 = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    stats_18_0 = dict(stats_22_5, dmi_kg=18.0)
    base_ch4 = 438.5

    # Default tannin_cost_tier is saf_ozut
    default_15 = apply_additives(
        base_ch4,
        stats_22_5,
        profile,
        ["kondanse_tanenler_ct"],
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 15.0},
    )
    det_15 = default_15["katki_detaylari"][0]
    assert det_15["tannin_cost_tier"] == "saf_ozut"
    assert det_15["maliyet_bazi"] == "aktif_ct_saf_ozut_22_5_kg_dmi_olcekli"
    assert det_15["aktif_madde_orani_referans"] == pytest.approx(1.0)
    assert default_15["toplam_katki_maliyeti_tl_gun"] == pytest.approx(43.525)

    default_30_18 = apply_additives(
        base_ch4,
        stats_18_0,
        profile,
        ["kondanse_tanenler_ct"],
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 30.0},
    )
    assert default_30_18["toplam_katki_maliyeti_tl_gun"] == pytest.approx(69.640)

    # Scenario bridge also defaults to saf_ozut
    scen_default = evaluate_additive_herd_scenario(
        base_ch4_g_day=base_ch4,
        ration_stats=stats_22_5,
        animal_profile=profile,
        selected_ids=["kondanse_tanenler_ct"],
        additives_data=additives,
    )
    assert scen_default["katki_sonucu"]["katki_detaylari"][0]["tannin_cost_tier"] == "saf_ozut"
    assert scen_default["katki_sonucu"]["toplam_katki_maliyeti_tl_gun"] == pytest.approx(43.525)

    # Explicit ticari_karisim at dose > 0 MUST NOT scale to active CT dose
    comm_15 = apply_additives(
        base_ch4,
        stats_22_5,
        profile,
        ["kondanse_tanenler_ct"],
        tannin_cost_tier="ticari_karisim",
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 15.0},
    )
    comm_det = comm_15["katki_detaylari"][0]
    assert comm_det["gunluk_maliyet_tl"] is None
    assert comm_15["toplam_katki_maliyeti_tl_gun"] is None
    assert comm_15["toplam_gunluk_maliyet_tl_gun"] is None
    assert comm_det["maliyet_bazi"] == "ticari_dusuk_doz_urun_farki_aktif_ct_olceklenemez"
    assert comm_det["ticari_karisim_referans_maliyet_tl_gun"] == pytest.approx(7.21)
    assert comm_det["ticari_karisim_referans_doz_urun_g_bas_gun"] == pytest.approx(14.5)
    assert comm_det["aktif_madde_orani_referans"] is None
    assert any("ölçeklenemez" in msg for msg in comm_15["uyarilar"])

    # ticari_karisim at dose == 0 returns 0.0 cost
    comm_0 = apply_additives(
        base_ch4,
        stats_22_5,
        profile,
        ["kondanse_tanenler_ct"],
        tannin_cost_tier="ticari_karisim",
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 0.0},
    )
    assert comm_0["katki_detaylari"][0]["gunluk_maliyet_tl"] == 0.0
    assert comm_0["toplam_katki_maliyeti_tl_gun"] == 0.0


def test_v1_2_5_dfm_usage_cap_separated_from_efficacy_plateau(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    # Metadata verification
    parent = next(
        item
        for item in additives["katki_maddeleri"]
        if item["id"] == "probiyotikler_ve_canli_maya"
    )
    dfm_meta = next(
        sub
        for sub in parent["alt_profiller"]
        if sub["id"] == "cok_suslu_bakteriyel_probiyotikler_dfm"
    )
    safety = dfm_meta["veteriner_guvenlik_sinirlari"]
    assert safety["ust_sinir_degeri"] == pytest.approx(5.0e10)
    assert safety["sinir_tipi"] == "onerilen_maksimum_kullanim_dozu"
    assert safety["pratik_etkinlik_platosu"] == pytest.approx(1.0e11)

    # 5.0e10 accepted and reports cap separately from plateau
    dfm_ok = apply_additives(
        base_ch4,
        stats,
        profile,
        ["cok_suslu_bakteriyel_probiyotikler_dfm"],
        additives_data=additives,
        custom_doses={"cok_suslu_bakteriyel_probiyotikler_dfm": 5.0e10},
    )
    det = dfm_ok["katki_detaylari"][0]
    assert det["doz_ust_esik_cfu_bas_gun"] == pytest.approx(5.0e10)
    assert det["pratik_etkinlik_platosu"] == pytest.approx(1.0e11)

    # 5.1e10 and 1.0e11 rejected
    for invalid_dose in (5.1e10, 1.0e11):
        with pytest.raises(ValueError, match="50000000000.0"):
            apply_additives(
                base_ch4,
                stats,
                profile,
                ["cok_suslu_bakteriyel_probiyotikler_dfm"],
                additives_data=additives,
                custom_doses={"cok_suslu_bakteriyel_probiyotikler_dfm": invalid_dose},
            )


def test_v1_2_5_asparagopsis_dairy_practical_upper_limit_25(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    asp_meta = next(
        item
        for item in additives["katki_maddeleri"]
        if item["id"] == "asparagopsis_kirmizi_deniz_yosunu"
    )
    safety = asp_meta["veteriner_guvenlik_sinirlari"]
    assert safety["sut_sigiri_pratik_ust_sinir_mg_kg_km"] == pytest.approx(25.0)
    assert safety["deneysel_yuksek_doz_uyari_esigi_mg_kg_km"] == pytest.approx(30.0)
    assert safety["doz_yanit_platosu_mg_kg_km"] == pytest.approx(49.81)
    assert safety["onayli_toksikolojik_ust_sinir"] is None

    asp_25 = apply_additives(
        base_ch4,
        stats,
        profile,
        ["asparagopsis_kirmizi_deniz_yosunu"],
        mode="arge_simulasyon",
        additives_data=additives,
        custom_doses={"asparagopsis_kirmizi_deniz_yosunu": 25.0},
    )
    det = asp_25["katki_detaylari"][0]
    assert asp_25["net_ch4_azalma_pct"] == pytest.approx(24.8)
    assert det["doz_etki_modeli"] == "sut_alt_grubu_referans_sabit_ust_doz_verisi_yetersiz"
    assert det["doz_ust_esik"] == pytest.approx(25.0)
    assert det["sut_sigiri_pratik_ust_sinir_mg_kg_km"] == pytest.approx(25.0)

    for invalid_dose in (25.1, 30.0):
        with pytest.raises(ValueError, match="25.0"):
            apply_additives(
                base_ch4,
                stats,
                profile,
                ["asparagopsis_kirmizi_deniz_yosunu"],
                mode="arge_simulasyon",
                additives_data=additives,
                custom_doses={"asparagopsis_kirmizi_deniz_yosunu": invalid_dose},
            )


# --- v2.2.1 Hardening Regression Tests ---


def test_v2_2_1_live_yeast_dynamic_cfu_per_gram_cap(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    # live_yeast_cfu_per_gram=2.0e10 -> dynamic cap = 5.0 g/head/day
    ok_res = apply_additives(
        base_ch4,
        stats,
        profile,
        ["saccharomyces_cerevisiae_canli_maya"],
        additives_data=additives,
        custom_doses={"saccharomyces_cerevisiae_canli_maya": 5.0},
        live_yeast_cfu_per_gram=2.0e10,
    )
    det = ok_res["katki_detaylari"][0]
    assert det["kullanilan_cfu_per_gram"] == pytest.approx(2.0e10)
    assert det["tahmini_cfu_bas_gun"] == pytest.approx(1.0e11)
    assert det["dinamik_ust_sinir_g_bas_gun"] == pytest.approx(5.0)

    # 5.1 g rejected at 2.0e10 CFU/g
    with pytest.raises(ValueError, match="5.0"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["saccharomyces_cerevisiae_canli_maya"],
            additives_data=additives,
            custom_doses={"saccharomyces_cerevisiae_canli_maya": 5.1},
            live_yeast_cfu_per_gram=2.0e10,
        )

    # Default effective_dose (5.0 g) must also be rejected when cfu/g is 5.0e10 (2.5e11 CFU)
    with pytest.raises(ValueError, match="2.0"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["saccharomyces_cerevisiae_canli_maya"],
            additives_data=additives,
            live_yeast_cfu_per_gram=5.0e10,
        )

    # Bridge forwarding + invalid live_yeast_cfu_per_gram
    with pytest.raises(ValueError, match="2.0"):
        evaluate_additive_herd_scenario(
            base_ch4,
            stats,
            profile,
            ["saccharomyces_cerevisiae_canli_maya"],
            additives_data=additives,
            live_yeast_cfu_per_gram=5.0e10,
        )
    for bad_cfu in (0.0, -1.0e9, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="live_yeast_cfu_per_gram"):
            apply_additives(
                base_ch4,
                stats,
                profile,
                ["saccharomyces_cerevisiae_canli_maya"],
                additives_data=additives,
                live_yeast_cfu_per_gram=bad_cfu,  # type: ignore[arg-type]
            )


def test_v2_2_1_ct_mode_dependent_dose_limits_and_asparagopsis_msg(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    # CT 40.0 rejected in tr_saha (cap 30.0)
    with pytest.raises(ValueError, match="30.0"):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["kondanse_tanenler_ct"],
            mode="tr_saha",
            additives_data=additives,
            custom_doses={"kondanse_tanenler_ct": 40.0},
        )

    # CT 40.0 accepted in arge_simulasyon as deneysel_yuksek_doz with warning
    ct_high = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        mode="arge_simulasyon",
        additives_data=additives,
        custom_doses={"kondanse_tanenler_ct": 40.0},
    )
    assert ct_high["katki_detaylari"][0]["doz_sinifi"] == "deneysel_yuksek_doz"
    assert ct_high["katki_detaylari"][0]["doz_ust_esik"] == pytest.approx(55.0)
    assert any("deneysel yüksek doz simülasyonudur" in w for w in ct_high["uyarilar"])

    # CT 55.1 rejected in both modes
    for mode, expected_cap in (("tr_saha", "30.0"), ("arge_simulasyon", "55.0")):
        with pytest.raises(ValueError, match=expected_cap):
            apply_additives(
                base_ch4,
                stats,
                profile,
                ["kondanse_tanenler_ct"],
                mode=mode,
                additives_data=additives,
                custom_doses={"kondanse_tanenler_ct": 55.1},
            )

    # Asparagopsis 25.1 error message must specify practical dairy cap & no approved tox limit
    with pytest.raises(
        ValueError,
        match=r"süt sığırı pratik doz üst sınırını \(25\.0 mg/kg KM; onaylı toksikolojik sınır tanımlı değil\)",
    ):
        apply_additives(
            base_ch4,
            stats,
            profile,
            ["asparagopsis_kirmizi_deniz_yosunu"],
            mode="arge_simulasyon",
            additives_data=additives,
            custom_doses={"asparagopsis_kirmizi_deniz_yosunu": 25.1},
        )


def test_v2_2_1_optimizer_scorecard_safety_margin_sync(phase1_data) -> None:
    feeds = phase1_data["feeds"]
    constraints = phase1_data["constraints"]
    profile = AnimalProfile()

    res = optimize_ration(profile, feeds, constraints, alpha=0.0, safety_margin_pct=5.0)
    assert res["feasible"] is True
    sc = res["scorecard"]
    assert sc["uygulanan_guvenlik_payi_pct"] == pytest.approx(5.0)
    assert sc["tum_sert_kisitlar_gecti"] is True
    assert sc["sert_kisitlar"]["hp_pct"]["min"] == pytest.approx(
        res["applied_bounds"]["hp_pct"][0]
    )
    assert sc["sert_kisitlar"]["nel_mcal"]["min"] == pytest.approx(
        res["applied_bounds"]["nel_mcal"][0]
    )

    for bad_margin in (-1.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="safety_margin_pct"):
            evaluate_three_tier_scorecard(
                res["ration_stats"],
                constraints,
                animal_profile=profile,
                ration_km=res["ration_km"],
                safety_margin_pct=bad_margin,  # type: ignore[arg-type]
            )


def test_v2_2_1_load_additives_strict_schema_validation(tmp_path, phase1_data) -> None:
    base = phase1_data["additives"]

    # Current data/additives_meta.json passes and keeps parent excluded from referans_kayitlari
    assert load_additives()["meta"]["versiyon"] == "1.2.0"
    parent_prob = next(
        x for x in base["katki_maddeleri"] if x["id"] == PARENT_PROBIOTIC_GROUP_ID
    )
    assert "referans_kayitlari" not in parent_prob["maliyet_parametreleri"]

    def save_and_load(payload, name: str):
        p = tmp_path / name
        p.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return load_additives(p)

    # Broken cost ordering: min > ort
    bad_cost = copy.deepcopy(base)
    bad_cost["katki_maddeleri"][0]["maliyet_parametreleri"]["gunluk_maliyet_tl_bas_referans"][
        "min"
    ] = 99.0
    with pytest.raises(ValueError, match="sıralaması sağlanmıyor"):
        save_and_load(bad_cost, "bad_cost.json")

    # Duplicate ID across parent/subprofiles
    dup_id = copy.deepcopy(base)
    dup_id["katki_maddeleri"][1]["id"] = dup_id["katki_maddeleri"][0]["id"]
    with pytest.raises(ValueError, match="yinelenen katkı id"):
        save_and_load(dup_id, "dup_parent_id.json")

    dup_sub_id = copy.deepcopy(base)
    for parent in dup_sub_id["katki_maddeleri"]:
        if parent["id"] == PARENT_PROBIOTIC_GROUP_ID:
            parent["alt_profiller"][1]["id"] = "kondanse_tanenler_ct"
    with pytest.raises(ValueError, match="yinelenen katkı id"):
        save_and_load(dup_sub_id, "dup_sub_id.json")

    # Broken dosage ordering: min > optimal
    bad_dose = copy.deepcopy(base)
    bad_dose["katki_maddeleri"][1]["onerilen_dozaj"]["min"] = 20.0
    with pytest.raises(ValueError, match="onerilen_dozaj"):
        save_and_load(bad_dose, "bad_dose.json")

    # Missing referans_kayitlari on a selectable additive
    missing_ref = copy.deepcopy(base)
    del missing_ref["katki_maddeleri"][2]["maliyet_parametreleri"]["referans_kayitlari"]
    with pytest.raises(ValueError, match="referans_kayitlari"):
        save_and_load(missing_ref, "missing_ref.json")


# --- v2.3 Mini Patch Regression Tests ---


def test_v2_3_ct_saf_ozut_missing_ref_or_active_ratio_protection(tmp_path, phase1_data) -> None:
    feeds = phase1_data["feeds"]
    base_additives = phase1_data["additives"]
    profile = AnimalProfile()
    stats = evaluate_ration_nutrients(SECTION_4_3_TMR, feeds, milk_L=profile.milk_L)
    base_ch4 = 438.5

    # 1. load_additives() must reject CT missing referans_kayitlari.saf_ozut
    no_saf_ozut = copy.deepcopy(base_additives)
    for item in no_saf_ozut["katki_maddeleri"]:
        if item["id"] == "kondanse_tanenler_ct":
            del item["maliyet_parametreleri"]["referans_kayitlari"]["saf_ozut"]
            break
    p = tmp_path / "ct_no_saf_ozut.json"
    p.write_text(json.dumps(no_saf_ozut, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="saf_ozut"):
        load_additives(p)

    # 2. apply_additives() must NOT fall back to 1.0 active ratio or maks cost when saf_ozut is missing
    res_missing_saf = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        tannin_cost_tier="saf_ozut",
        additives_data=no_saf_ozut,
        custom_doses={"kondanse_tanenler_ct": 15.0},
    )
    det_missing = res_missing_saf["katki_detaylari"][0]
    assert det_missing["gunluk_maliyet_tl"] is None
    assert det_missing["aktif_madde_orani_referans"] is None
    assert res_missing_saf["toplam_katki_maliyeti_tl_gun"] is None
    assert any("maliyet hesaplanmadı" in msg for msg in res_missing_saf["uyarilar"])

    # 3. apply_additives() must return None cost when saf_ozut.aktif_madde_orani is None
    null_ratio = copy.deepcopy(base_additives)
    for item in null_ratio["katki_maddeleri"]:
        if item["id"] == "kondanse_tanenler_ct":
            item["maliyet_parametreleri"]["referans_kayitlari"]["saf_ozut"][
                "aktif_madde_orani"
            ] = None
            break
    res_null_ratio = apply_additives(
        base_ch4,
        stats,
        profile,
        ["kondanse_tanenler_ct"],
        tannin_cost_tier="saf_ozut",
        additives_data=null_ratio,
        custom_doses={"kondanse_tanenler_ct": 15.0},
    )
    assert res_null_ratio["katki_detaylari"][0]["gunluk_maliyet_tl"] is None
    assert res_null_ratio["toplam_katki_maliyeti_tl_gun"] is None
    assert any("aktif_madde_orani" in msg for msg in res_null_ratio["uyarilar"])

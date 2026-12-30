"""Core ruminant requirement, nutrient, methane, additive, and herd-impact engine (v1.2.1)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import pandas as pd

from .data_loader import (
    PARENT_PROBIOTIC_GROUP_ID,
    get_selectable_additives,
    load_additives,
)

MILK_DENSITY_KG_PER_L = 1.03
ME_TO_NEL_NASEM_2021 = 0.66
CH4_ENERGY_MJ_PER_KG = 55.65
MJ_PER_MCAL = 4.184
NIU_EU_ANIMAL_C_RMSPE_PCT = 14.6

VALID_ADDITIVE_MODES: frozenset[str] = frozenset({"tr_saha", "arge_simulasyon"})
VALID_TANNIN_COST_TIERS: frozenset[str] = frozenset({"ticari_karisim", "saf_ozut"})

REFERENCE_DMI_KG_DAY = 22.5
KM_BASED_ADDITIVE_IDS: frozenset[str] = frozenset(
    {
        "asparagopsis_kirmizi_deniz_yosunu",
        "kondanse_tanenler_ct",
        "esansiyel_yag_karisimlari_eo",
    }
)
HEAD_DAY_BASED_ADDITIVE_IDS: frozenset[str] = frozenset(
    {
        "saccharomyces_cerevisiae_canli_maya",
        "cok_suslu_bakteriyel_probiyotikler_dfm",
    }
)
SCENARIO_INTERPOLATION_MODEL = "meta_analiz_bant_senaryo_interpolasyonu"
SCENARIO_INTERPOLATION_NOTE = (
    "Meta-analiz alt-orta-üst bandı üzerinden senaryo interpolasyonudur; "
    "tekil klinik doz-cevap eğrisi değildir."
)


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} sayısal olmalıdır, verilen: {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} sonlu bir sayı olmalıdır (NaN/inf yasak), verilen: {value!r}")
    return fval


def _require_positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} pozitif tam sayı (int) olmalıdır, verilen: {value!r}")
    return value


@dataclass(frozen=True)
class AnimalProfile:
    """Dairy cow physiological and production profile (NASEM 2021 binary parity)."""

    bw_kg: float = 650.0
    milk_L: float = 30.0
    milk_fat_pct: float = 3.80
    milk_protein_pct: float = 3.20
    milk_lactose_pct: float = 4.85
    dim: int = 100
    bcs: float = 3.0
    parity: int = 1

    def __post_init__(self) -> None:
        bw = _require_finite_float(self.bw_kg, "bw_kg")
        if bw <= 0.0:
            raise ValueError(f"bw_kg pozitif olmalıdır, verilen: {self.bw_kg}")

        milk = _require_finite_float(self.milk_L, "milk_L")
        if milk < 0.0:
            raise ValueError(f"milk_L negatif olamaz, verilen: {self.milk_L}")

        fat = _require_finite_float(self.milk_fat_pct, "milk_fat_pct")
        if not (0.0 < fat <= 15.0):
            raise ValueError(f"milk_fat_pct (0.0, 15.0] aralığında olmalıdır, verilen: {fat}")

        prot = _require_finite_float(self.milk_protein_pct, "milk_protein_pct")
        if not (0.0 < prot <= 10.0):
            raise ValueError(
                f"milk_protein_pct (0.0, 10.0] aralığında olmalıdır, verilen: {prot}"
            )

        lac = _require_finite_float(self.milk_lactose_pct, "milk_lactose_pct")
        if not (0.0 < lac <= 10.0):
            raise ValueError(
                f"milk_lactose_pct (0.0, 10.0] aralığında olmalıdır, verilen: {lac}"
            )

        _require_positive_int(self.dim, "dim")

        bcs = _require_finite_float(self.bcs, "bcs")
        if not (1.0 <= bcs <= 5.0):
            raise ValueError(f"bcs [1.0, 5.0] aralığında olmalıdır, verilen: {bcs}")

        if isinstance(self.parity, bool) or not isinstance(self.parity, int) or self.parity not in (0, 1):
            raise ValueError(
                "parity NASEM (2021) ikili kodlamasına göre 0 (Primipar) veya 1 (Multipar) "
                f"tam sayı olmalıdır, verilen: {self.parity!r}"
            )


def calculate_animal_requirements(profile: AnimalProfile) -> dict[str, float]:
    """Calculate full-precision NASEM (2021) energy/DMI requirements and ECM/FCM4 benchmarks."""
    bw075 = float(profile.bw_kg**0.75)
    milk_kg = float(profile.milk_L * MILK_DENSITY_KG_PER_L)
    fat = float(profile.milk_fat_pct / 100.0)
    prot = float(profile.milk_protein_pct / 100.0)
    lac = float(profile.milk_lactose_pct / 100.0)

    # Tyrrell & Reid (1965) / DRMS ECM and 4% FCM
    ecm_kg = float(0.327 * milk_kg + 12.95 * (milk_kg * fat) + 7.65 * (milk_kg * prot))
    fcm4_kg = float(0.4 * milk_kg + 15.0 * (milk_kg * fat))

    # NASEM (2021) maintenance and lactation net energy
    nel_maint_mcal = float(0.10 * bw075)
    nel_milk_mcal = float((9.29 * fat + 5.85 * prot + 3.95 * lac) * milk_kg)
    nel_total_mcal = float(nel_maint_mcal + nel_milk_mcal)
    me_total_mcal = float(nel_total_mcal / ME_TO_NEL_NASEM_2021)

    # de Souza et al. (2019) / NASEM (2021) DMI prediction
    dmi_base = (
        (3.7 + 5.7 * profile.parity)
        + 0.305 * nel_milk_mcal
        + 0.022 * profile.bw_kg
        + (-0.689 - 1.87 * profile.parity) * profile.bcs
    )
    lag_factor = 1.0 - (0.212 + 0.136 * profile.parity) * math.exp(-0.053 * profile.dim)
    dmi_nasem_kg = float(dmi_base * lag_factor)

    return {
        "bw075": bw075,
        "milk_kg": milk_kg,
        "ecm_kg": ecm_kg,
        "fcm4_kg": fcm4_kg,
        "nel_maint_mcal": nel_maint_mcal,
        "nel_milk_mcal": nel_milk_mcal,
        "nel_total_mcal": nel_total_mcal,
        "me_total_mcal": me_total_mcal,
        "dmi_nasem_kg": dmi_nasem_kg,
    }


def evaluate_ration_nutrients(
    ration_km: Mapping[str, float],
    feeds_df: pd.DataFrame,
    milk_L: float = 30.0,
) -> dict[str, float | str | None]:
    """Compute exact (unrounded) nutrient, fiber, mineral, energy, and cost totals for a TMR."""
    milk_val = _require_finite_float(milk_L, "milk_L")
    if milk_val < 0.0:
        raise ValueError(f"milk_L negatif olamaz, verilen: {milk_L}")
    if len(ration_km) == 0:
        raise ValueError("ration_km boş olamaz.")

    feed_lookup = feeds_df.set_index("yem_adi")
    unknown_feeds = [name for name in ration_km if name not in feed_lookup.index]
    if unknown_feeds:
        raise ValueError(f"feeds_df içinde bulunmayan yemler: {unknown_feeds}")

    dmi_kg = 0.0
    yas_kg = 0.0
    maliyet_tl_gun = 0.0
    kaba_kg = 0.0
    hp_sum = 0.0
    ndf_sum = 0.0
    fndf_sum = 0.0
    adf_sum = 0.0
    pendf_1_18_sum = 0.0
    pendf_8_mm_sum = 0.0
    nisasta_sum = 0.0
    nfc_sum = 0.0
    ee_sum = 0.0
    kul_sum = 0.0
    me_mcal = 0.0
    nel_mcal = 0.0
    gei_mj = 0.0
    ca_sum = 0.0
    p_sum = 0.0

    for feed_name, raw_qty in ration_km.items():
        qty_km = _require_finite_float(raw_qty, f"ration_km['{feed_name}']")
        if qty_km < 0.0:
            raise ValueError(f"'{feed_name}' için negatif KM miktarı: {raw_qty}")
        if qty_km == 0.0:
            continue

        row = feed_lookup.loc[feed_name]
        km_ratio = float(row["km_yuzde"]) / 100.0
        qty_yas = qty_km / km_ratio
        ndf_val = float(row["ndf_yuzde_km"])

        dmi_kg += qty_km
        yas_kg += qty_yas
        maliyet_tl_gun += qty_yas * float(row["fiyat_tl_kg_yas"])
        hp_sum += qty_km * float(row["hp_yuzde_km"])
        ndf_sum += qty_km * ndf_val
        adf_sum += qty_km * float(row["adf_yuzde_km"])
        pendf_1_18_sum += qty_km * ndf_val * float(row["pef_1_18"])
        pendf_8_mm_sum += qty_km * ndf_val * float(row["pef_8_mm"])
        nisasta_sum += qty_km * float(row["nisasta_yuzde_km"])
        nfc_sum += qty_km * float(row["nfc_yuzde_km"])
        ee_sum += qty_km * float(row["yag_ee_yuzde_km"])
        kul_sum += qty_km * float(row["kul_yuzde_km"])
        me_mcal += qty_km * float(row["me_mcal_kg_km"])
        nel_mcal += qty_km * float(row["nel_mcal_kg_km"])
        gei_mj += qty_km * float(row["ge_mj_kg_km"])
        ca_sum += qty_km * float(row["ca_yuzde_km"])
        p_sum += qty_km * float(row["p_yuzde_km"])

        if str(row["tur"]) == "kaba":
            kaba_kg += qty_km
            fndf_sum += qty_km * ndf_val

    if dmi_kg <= 0.0:
        raise ValueError("Toplam kuru madde tüketimi (dmi_kg) sıfırdan büyük olmalıdır.")

    ca_pct = ca_sum / dmi_kg
    p_pct = p_sum / dmi_kg
    de_ge_est_pct = ((me_mcal * MJ_PER_MCAL) / (0.82 * gei_mj)) * 100.0 if gei_mj > 0.0 else 0.0
    maliyet_tl_L_sut: float | None = (maliyet_tl_gun / milk_val) if milk_val > 0.0 else None

    return {
        "dmi_kg": dmi_kg,
        "yas_kg": yas_kg,
        "maliyet_tl_gun": maliyet_tl_gun,
        "maliyet_tl_L_sut": maliyet_tl_L_sut,
        "hp_pct": hp_sum / dmi_kg,
        "ndf_pct": ndf_sum / dmi_kg,
        "fndf_pct": fndf_sum / dmi_kg,
        "adf_pct": adf_sum / dmi_kg,
        "pendf_1_18_pct": pendf_1_18_sum / dmi_kg,
        "pendf_8_mm_pct": pendf_8_mm_sum / dmi_kg,
        "pendf_kaynak": "pef_katsayisindan_tahmini_psps_olcumu_degil",
        "nisasta_pct": nisasta_sum / dmi_kg,
        "nfc_pct": nfc_sum / dmi_kg,
        "ee_pct": ee_sum / dmi_kg,
        "kul_pct": kul_sum / dmi_kg,
        "me_mcal": me_mcal,
        "nel_mcal": nel_mcal,
        "gei_mj": gei_mj,
        "de_ge_est_pct": de_ge_est_pct,
        "ca_pct": ca_pct,
        "p_pct": p_pct,
        "ca_p_orani": ca_pct / p_pct if p_pct > 0.0 else 0.0,
        "kaba_yem_orani_pct": (kaba_kg / dmi_kg) * 100.0,
    }


def predict_enteric_methane(
    ration_stats: Mapping[str, Any],
    animal_profile: AnimalProfile,
) -> dict[str, Any]:
    """Predict basal enteric methane using Niu (2018), IPCC (2019), and NASEM (2021)."""
    dmi = _require_finite_float(ration_stats["dmi_kg"], "dmi_kg")
    if dmi <= 0.0:
        raise ValueError("predict_enteric_methane için dmi_kg pozitif olmalıdır.")

    ndf_pct = _require_finite_float(ration_stats["ndf_pct"], "ndf_pct")
    ee_pct = _require_finite_float(ration_stats["ee_pct"], "ee_pct")
    gei_mj = _require_finite_float(ration_stats["gei_mj"], "gei_mj")
    de_ge_est_pct = _require_finite_float(ration_stats["de_ge_est_pct"], "de_ge_est_pct")

    if ndf_pct < 0.0 or ee_pct < 0.0 or gei_mj < 0.0:
        raise ValueError("ndf_pct, ee_pct ve gei_mj negatif olamaz.")

    reqs = calculate_animal_requirements(animal_profile)
    ecm_kg = reqs["ecm_kg"]

    # 1. Niu et al. (2018) Eq (23) EU Animal_C
    niu_ch4 = (
        -52.2
        + 13.0 * dmi
        - 10.9 * ee_pct
        + 2.8 * ndf_pct
        + 7.26 * animal_profile.milk_fat_pct
        + 0.154 * animal_profile.bw_kg
    )
    rmspe_frac = NIU_EU_ANIMAL_C_RMSPE_PCT / 100.0

    # 2. IPCC (2019) Tier 2 dynamic Ym selection
    if ndf_pct <= 35.0 and de_ge_est_pct >= 70.0:
        ym_pct = 5.7
        uygulanan_ipcc_kosulu = "NDF <= 35.0% KM ve DE/GE >= 70.0% -> Ym = 5.7%"
        ym_gerekce = (
            f"Yüksek sindirilebilir enerji (DE/GE≈{de_ge_est_pct:.2f}% ≥ %70) ve "
            f"düşük-orta NDF ({ndf_pct:.2f}% ≤ %35) nedeniyle IPCC (2019) Tablo 10.12 Ym = %5.7."
        )
    elif ndf_pct > 35.0 and de_ge_est_pct >= 70.0:
        ym_pct = 6.0
        uygulanan_ipcc_kosulu = "NDF > 35.0% KM ve DE/GE >= 70.0% -> Ym = 6.0%"
        ym_gerekce = (
            f"Yüksek sindirilebilir enerji (DE/GE≈{de_ge_est_pct:.2f}% ≥ %70) ve "
            f"yüksek NDF ({ndf_pct:.2f}% > %35) nedeniyle IPCC (2019) Tablo 10.12 Ym = %6.0."
        )
    else:
        ym_pct = 6.3
        uygulanan_ipcc_kosulu = "DE/GE < 70.0% -> Ym = 6.3%"
        ym_gerekce = (
            f"Orta sindirilebilir enerji (DE/GE≈{de_ge_est_pct:.2f}% < %70) nedeniyle "
            f"IPCC (2019) Tablo 10.12 muhafazakâr varsayılan Ym = %6.3."
        )

    ipcc_ch4 = (gei_mj * (ym_pct / 100.0) / CH4_ENERGY_MJ_PER_KG) * 1000.0

    # 3. NASEM (2021) Eq 14-1a (FA estimated from EE - 1.0, dNDF at 50% NDF digestibility)
    fa_pct_est = max(0.0, ee_pct - 1.0)
    dndf_pct_est = ndf_pct * 0.50
    nasem_ch4_mcal = 0.294 * dmi - 0.347 * fa_pct_est + 0.0409 * dndf_pct_est
    nasem_ch4_g = (nasem_ch4_mcal * MJ_PER_MCAL / CH4_ENERGY_MJ_PER_KG) * 1000.0

    return {
        "niu_eu_animal_c": {
            "denklem": "Niu vd. (2018) Eq (23) EU Animal_C",
            "ch4_g_day": niu_ch4,
            "ch4_g_kg_dmi": niu_ch4 / dmi,
            "ch4_g_kg_ecm": (niu_ch4 / ecm_kg) if ecm_kg > 0.0 else None,
            "rmspe_pct": NIU_EU_ANIMAL_C_RMSPE_PCT,
            "bant_tipi": "rmspe_tahmin_bandi_guven_araligi_degil",
            "alt_sinir_g_day": niu_ch4 * (1.0 - rmspe_frac),
            "ust_sinir_g_day": niu_ch4 * (1.0 + rmspe_frac),
        },
        "ipcc_2019_tier2": {
            "denklem": "IPCC (2019) Vol. 4 Ch. 10 Eq. 10.21 Tier 2",
            "ym_pct": ym_pct,
            "ndf_pct": ndf_pct,
            "de_ge_est_pct": de_ge_est_pct,
            "uygulanan_ipcc_kosulu": uygulanan_ipcc_kosulu,
            "ym_gerekce": ym_gerekce,
            "gei_mj": gei_mj,
            "ch4_g_day": ipcc_ch4,
            "ch4_g_kg_dmi": ipcc_ch4 / dmi,
            "ch4_g_kg_ecm": (ipcc_ch4 / ecm_kg) if ecm_kg > 0.0 else None,
        },
        "nasem_2021_eq14_1a": {
            "denklem": "NASEM (2021) Ch. 14 Eq 14-1a",
            "fa_pct_est": fa_pct_est,
            "dndf_pct_est": dndf_pct_est,
            "ch4_mcal_day": nasem_ch4_mcal,
            "ch4_g_day": nasem_ch4_g,
            "ch4_g_kg_dmi": nasem_ch4_g / dmi,
            "ch4_g_kg_ecm": (nasem_ch4_g / ecm_kg) if ecm_kg > 0.0 else None,
            "metadata": {
                "FA_source": "estimated_from_EE",
                "FA_method": "EE_minus_1.0",
                "FA_confidence": "estimated",
                "ndf_digestibility_assumption_pct": 50.0,
            },
        },
    }


def _extract_finite_opt(mapping: Mapping[str, Any], key: str) -> float | None:
    if not isinstance(mapping, Mapping) or key not in mapping:
        return None
    val = mapping.get(key)
    if val is None or isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _interpolate_piecewise_ch4(
    dose: float,
    d_min: float,
    d_opt: float,
    d_max: float,
    e_min: float,
    e_opt: float,
    e_max: float,
) -> float:
    """Piecewise linear CH4 reduction (%) interpolation across meta-analysis min/optimal/max."""
    if dose <= 0.0:
        return 0.0
    if dose < d_min:
        return e_min * (dose / d_min)
    if dose <= d_opt:
        if d_opt == d_min:
            return e_opt
        return e_min + ((dose - d_min) / (d_opt - d_min)) * (e_opt - e_min)
    if dose <= d_max:
        if d_max == d_opt:
            return e_max
        return e_opt + ((dose - d_opt) / (d_max - d_opt)) * (e_max - e_opt)
    return e_max


def _resolve_additive_dose_upper_limit(
    item: Mapping[str, Any],
    mode: str = "tr_saha",
    live_yeast_cfu_per_gram: float | None = None,
) -> float:
    if mode not in VALID_ADDITIVE_MODES:
        raise ValueError(f"Geçersiz mod '{mode}'. İzin verilenler: {sorted(VALID_ADDITIVE_MODES)}")
    safety = item["veteriner_guvenlik_sinirlari"]
    aid = str(item.get("id", ""))

    if aid == "saccharomyces_cerevisiae_canli_maya":
        cfu_plateau = float(safety.get("pratik_etkinlik_platosu", 1.0e11))
        if live_yeast_cfu_per_gram is not None:
            cfu_val = _require_finite_float(live_yeast_cfu_per_gram, "live_yeast_cfu_per_gram")
            if cfu_val <= 0.0:
                raise ValueError(
                    f"live_yeast_cfu_per_gram pozitif olmalıdır, verilen: {live_yeast_cfu_per_gram}"
                )
            return cfu_plateau / cfu_val
        if (
            "ust_sinir_degeri_g_bas_gun" in safety
            and safety["ust_sinir_degeri_g_bas_gun"] is not None
        ):
            return float(safety["ust_sinir_degeri_g_bas_gun"])
        ref_cfu = float(safety.get("cfu_per_gram_referans", 1.0e10))
        return cfu_plateau / ref_cfu

    if aid == "kondanse_tanenler_ct":
        if mode == "tr_saha":
            rec_max = _extract_finite_opt(item.get("onerilen_dozaj", {}), "maks")
            return float(rec_max) if rec_max is not None else 30.0
        return float(safety["toplam_diyet_ct_yuksek_risk_gostergesi_g_kg_km"])

    if (
        "ust_sinir_degeri_g_bas_gun" in safety
        and safety["ust_sinir_degeri_g_bas_gun"] is not None
    ):
        return float(safety["ust_sinir_degeri_g_bas_gun"])
    if (
        "sut_sigiri_pratik_ust_sinir_mg_kg_km" in safety
        and safety["sut_sigiri_pratik_ust_sinir_mg_kg_km"] is not None
    ):
        return float(safety["sut_sigiri_pratik_ust_sinir_mg_kg_km"])
    if "ust_sinir_degeri" in safety and safety["ust_sinir_degeri"] is not None:
        return float(safety["ust_sinir_degeri"])
    if (
        "deneysel_yuksek_doz_uyari_esigi_mg_kg_km" in safety
        and safety["deneysel_yuksek_doz_uyari_esigi_mg_kg_km"] is not None
    ):
        return float(safety["deneysel_yuksek_doz_uyari_esigi_mg_kg_km"])
    raise ValueError(
        f"'{item.get('id', '<bilinmeyen>')}' için veteriner güvenlik üst eşiği tanımlı değil."
    )


def apply_additives(
    base_ch4_g_day: float,
    ration_stats: Mapping[str, Any],
    animal_profile: AnimalProfile,
    selected_ids: Sequence[str],
    mode: str = "tr_saha",
    tannin_cost_tier: str = "saf_ozut",
    additives_data: Mapping[str, Any] | None = None,
    custom_doses: Mapping[str, float] | None = None,
    live_yeast_cfu_per_gram: float | None = None,
) -> dict[str, Any]:
    """Apply up to 2 licensed/R&D natural additives using the multiplicative sub-additive rule."""
    base_ch4 = _require_finite_float(base_ch4_g_day, "base_ch4_g_day")
    if base_ch4 < 0.0:
        raise ValueError(f"base_ch4_g_day negatif olamaz, verilen: {base_ch4_g_day}")
    if mode not in VALID_ADDITIVE_MODES:
        raise ValueError(f"Geçersiz mod '{mode}'. İzin verilenler: {sorted(VALID_ADDITIVE_MODES)}")
    if tannin_cost_tier not in VALID_TANNIN_COST_TIERS:
        raise ValueError(
            f"Geçersiz tannin_cost_tier '{tannin_cost_tier}'. "
            f"İzin verilenler: {sorted(VALID_TANNIN_COST_TIERS)}"
        )

    validated_live_yeast_cfu: float | None = None
    if live_yeast_cfu_per_gram is not None:
        validated_live_yeast_cfu = _require_finite_float(
            live_yeast_cfu_per_gram, "live_yeast_cfu_per_gram"
        )
        if validated_live_yeast_cfu <= 0.0:
            raise ValueError(
                f"live_yeast_cfu_per_gram pozitif olmalıdır, verilen: {live_yeast_cfu_per_gram}"
            )

    base_dmi_kg = _require_finite_float(ration_stats["dmi_kg"], "dmi_kg")
    if base_dmi_kg <= 0.0:
        raise ValueError(f"dmi_kg pozitif olmalıdır, verilen: {base_dmi_kg}")

    payload = additives_data if additives_data is not None else load_additives()
    rule = payload["coklu_katki_kurali"]
    max_concurrent = int(rule["maks_es_zamanli_katki"])
    disallow_same_group = bool(rule["ayni_ana_grup_cift_secim_yasak"])
    selectable = get_selectable_additives(payload)

    ids = list(selected_ids)
    if len(ids) != len(set(ids)):
        raise ValueError(f"Aynı katkı birden fazla kez seçilemez: {ids}")

    for additive_id in ids:
        if additive_id == PARENT_PROBIOTIC_GROUP_ID:
            raise ValueError(
                f"Üst grup '{PARENT_PROBIOTIC_GROUP_ID}' (%4.25 birleşik ortalama) doğrudan "
                "kullanılamaz. 'saccharomyces_cerevisiae_canli_maya' veya "
                "'cok_suslu_bakteriyel_probiyotikler_dfm' seçiniz."
            )
        if additive_id not in selectable:
            raise ValueError(
                f"Bilinmeyen katkı ID: '{additive_id}'. "
                f"Geçerli ID'ler: {list(selectable.keys())}"
            )

    if len(ids) > max_concurrent:
        raise ValueError(
            f"Hristov vd. (2025) kuralı gereği aynı anda en fazla {max_concurrent} katkı seçilebilir "
            f"(verilen: {len(ids)})."
        )

    validated_doses: dict[str, tuple[float, float]] = {}
    if custom_doses is not None:
        for aid, raw_dose in custom_doses.items():
            if aid not in selectable:
                raise ValueError(
                    f"custom_doses içinde bilinmeyen katkı ID: '{aid}'. "
                    f"Geçerli ID'ler: {list(selectable.keys())}"
                )
            if aid not in ids:
                raise ValueError(
                    f"custom_doses içinde seçilmemiş katkı bulundu: '{aid}'. "
                    "Yalnızca selected_ids içindeki katkılar için özel doz verilebilir."
                )
            dose_val = _require_finite_float(raw_dose, f"custom_doses['{aid}']")
            if dose_val < 0.0:
                raise ValueError(
                    f"Katkı '{aid}' için negatif doz verilemez: {dose_val}."
                )
            item = selectable[aid]
            upper_limit = _resolve_additive_dose_upper_limit(
                item,
                mode=mode,
                live_yeast_cfu_per_gram=validated_live_yeast_cfu,
            )
            if aid == "asparagopsis_kirmizi_deniz_yosunu":
                if dose_val > upper_limit:
                    raise ValueError(
                        f"Katkı '{aid}' ({item['ad_tr']}) için verilen doz ({dose_val}) "
                        f"süt sığırı pratik doz üst sınırını ({upper_limit} mg/kg KM; "
                        "onaylı toksikolojik sınır tanımlı değil) aşıyor."
                    )
            elif aid == "saccharomyces_cerevisiae_canli_maya":
                used_cfu = (
                    validated_live_yeast_cfu
                    if validated_live_yeast_cfu is not None
                    else float(item["veteriner_guvenlik_sinirlari"].get("cfu_per_gram_referans", 1.0e10))
                )
                if dose_val * used_cfu > 1.0e11 + 1e-6:
                    raise ValueError(
                        f"Katkı '{aid}' ({item['ad_tr']}) için verilen doz ({dose_val} g/baş/gün, "
                        f"{dose_val * used_cfu:.3e} CFU/baş/gün) dinamik üst sınırı "
                        f"({upper_limit} g/baş/gün; 1.0e11 CFU/baş/gün) aşıyor."
                    )
            elif dose_val > upper_limit:
                raise ValueError(
                    f"Katkı '{aid}' ({item['ad_tr']}) için verilen doz ({dose_val}) "
                    f"veteriner güvenlik üst eşiğini ({upper_limit}) aşıyor."
                )
            validated_doses[aid] = (dose_val, upper_limit)

    seen_groups: dict[str, str] = {}
    for additive_id in ids:
        item = selectable[additive_id]
        group_code = str(item["ana_grup_kodu"])
        if disallow_same_group and group_code in seen_groups:
            raise ValueError(
                f"Aynı ana gruptan ('{group_code}') birden fazla katkı seçilemez: "
                f"'{seen_groups[group_code]}' ve '{additive_id}'."
            )
        seen_groups[group_code] = additive_id

        if mode == "tr_saha" and not bool(item["tr_ruhsatli"]):
            raise ValueError(
                f"'{additive_id}' Türkiye'de ruhsatlı değildir (tr_ruhsatli=False) ve "
                "'tr_saha' modunda seçilemez. Akademik simülasyon için mode='arge_simulasyon' kullanınız."
            )

    katki_detaylari: list[dict[str, Any]] = []
    kirmizi_uyarilar: list[str] = []
    uyarilar: list[str] = []
    reduction_fracs: list[float] = []
    missing_ch4_effect = False
    missing_cost = False
    toplam_katki_maliyeti_acc = 0.0
    dolayli_yogunluk_azalma_pct = 0.0
    sara_ph_koruma = False
    dmi_multiplier = 1.0
    milk_multiplier = 1.0

    for additive_id in ids:
        item = selectable[additive_id]
        ch4_block = item["ch4_azalma_yuzde"]
        uretim_block = ch4_block["uretim_gunluk_min_ort_maks"]
        dosage_block = item.get("onerilen_dozaj", {})
        cost_params = item["maliyet_parametreleri"]
        cost_tl_block = cost_params["gunluk_maliyet_tl_bas_referans"]
        safety = item["veteriner_guvenlik_sinirlari"]

        d_min = _extract_finite_opt(dosage_block, "min")
        d_opt = _extract_finite_opt(dosage_block, "optimal")
        d_max = _extract_finite_opt(dosage_block, "maks")

        effective_dose = validated_doses[additive_id][0] if additive_id in validated_doses else d_opt
        is_zero_dose = effective_dose is not None and effective_dose == 0.0

        # Cost basis and DMI scaling (KM-based additives scale with actual DMI / 22.5)
        aktif_madde_orani_ref: float | None = None
        ticari_karisim_ref_cost: float | None = None
        ticari_karisim_ref_dose: float | None = None
        if additive_id == "kondanse_tanenler_ct":
            doz_bazi = "kg_km"
            ref_records = cost_params.get("referans_kayitlari")
            if tannin_cost_tier == "saf_ozut":
                saf_ref = ref_records.get("saf_ozut") if isinstance(ref_records, Mapping) else None
                if isinstance(saf_ref, Mapping):
                    ref_dose = _extract_finite_opt(saf_ref, "referans_doz")
                    ref_cost = _extract_finite_opt(saf_ref, "gunluk_maliyet_tl")
                    ref_dmi = _extract_finite_opt(saf_ref, "referans_dmi_kg_gun") or REFERENCE_DMI_KG_DAY
                    aktif_madde_orani_ref = _extract_finite_opt(saf_ref, "aktif_madde_orani")
                else:
                    ref_dose = None
                    ref_cost = None
                    ref_dmi = REFERENCE_DMI_KG_DAY
                    aktif_madde_orani_ref = None
                dmi_scale = base_dmi_kg / ref_dmi
                maliyet_bazi = "aktif_ct_saf_ozut_22_5_kg_dmi_olcekli"
                has_valid_active_ratio = (
                    aktif_madde_orani_ref is not None
                    and 0.0 < aktif_madde_orani_ref <= 1.0
                )
                if is_zero_dose:
                    cost_tl: float | None = 0.0
                elif (
                    isinstance(saf_ref, Mapping)
                    and has_valid_active_ratio
                    and effective_dose is not None
                    and ref_dose is not None
                    and ref_dose > 0.0
                    and ref_cost is not None
                ):
                    cost_tl = ref_cost * (effective_dose / ref_dose) * dmi_scale
                else:
                    cost_tl = None
                    missing_cost = True
                    uyarilar.append(
                        f"Katkı '{additive_id}' için 'saf_ozut' referans kaydı, aktif_madde_orani "
                        "veya referans doz/maliyet eksik/doğrulanmamış; maliyet hesaplanmadı (None)."
                    )
            else:
                ticari_ref = (
                    ref_records.get("ticari_karisim") if isinstance(ref_records, Mapping) else None
                )
                if isinstance(ticari_ref, Mapping):
                    ticari_karisim_ref_cost = _extract_finite_opt(ticari_ref, "gunluk_maliyet_tl")
                    ticari_karisim_ref_dose = _extract_finite_opt(ticari_ref, "referans_doz")
                else:
                    ticari_karisim_ref_cost = _extract_finite_opt(cost_tl_block, "ort")
                    ticari_karisim_ref_dose = 14.5
                ref_dose = ticari_karisim_ref_dose
                ref_cost = ticari_karisim_ref_cost
                dmi_scale = base_dmi_kg / REFERENCE_DMI_KG_DAY
                maliyet_bazi = "ticari_dusuk_doz_urun_farki_aktif_ct_olceklenemez"
                aktif_madde_orani_ref = None
                if is_zero_dose:
                    cost_tl = 0.0
                else:
                    cost_tl = None
                    missing_cost = True
                    uyarilar.append(
                        "Kondanse tanenler için 'ticari_karisim' referansı (7.21 TL/gün, "
                        "14.5 g ürün/baş/gün, monensin karşılaştırmalı ek maliyet; aktif CT oranı "
                        "bilinmiyor) g CT/kg KM aktif madde dozuna ölçeklenemez; referans doz/aktif "
                        "madde uyumsuzluğu nedeniyle maliyet hesaplanmadı (None). Aktif CT "
                        "ölçeklemesi için tannin_cost_tier='saf_ozut' kullanınız."
                    )
        else:
            if additive_id in KM_BASED_ADDITIVE_IDS:
                doz_bazi = "kg_km"
                dmi_scale = base_dmi_kg / REFERENCE_DMI_KG_DAY
                maliyet_bazi = "referans_aktif_madde_veya_urun_22_5_kg_dmi_olcekli"
            else:
                doz_bazi = "bas_gun"
                dmi_scale = 1.0
                maliyet_bazi = "bas_gun_referans_dmi_bagimsiz"

            ref_dose = d_opt
            ref_cost = _extract_finite_opt(cost_tl_block, "ort")

            if is_zero_dose:
                cost_tl = 0.0
            elif (
                effective_dose is not None
                and ref_dose is not None
                and ref_dose > 0.0
                and ref_cost is not None
            ):
                cost_tl = ref_cost * (effective_dose / ref_dose) * dmi_scale
            else:
                cost_tl = None
                missing_cost = True
                uyarilar.append(
                    f"Katkı '{additive_id}' için referans doz veya maliyet eksik; "
                    "maliyet hesaplanmadı (None)."
                )

        # CH4 effect scaling with transparent model tag
        if additive_id == "saccharomyces_cerevisiae_canli_maya":
            ch4_pct: float | None = 0.0
            doz_etki_modeli = "dogrudan_metan_etkisi_yok"
        elif additive_id == "asparagopsis_kirmizi_deniz_yosunu":
            e_min = _extract_finite_opt(uretim_block, "min")
            e_opt = _extract_finite_opt(ch4_block, "sut_varsayilan_model_degeri")
            has_dairy_refs = (
                d_min is not None
                and d_opt is not None
                and e_min is not None
                and e_opt is not None
                and 0.0 < d_min <= d_opt
            )
            if has_dairy_refs:
                if is_zero_dose:
                    ch4_pct = 0.0
                    doz_etki_modeli = SCENARIO_INTERPOLATION_MODEL
                elif effective_dose is None:
                    ch4_pct = None
                    missing_ch4_effect = True
                    doz_etki_modeli = "etki_verisi_yetersiz"
                    uyarilar.append(
                        f"Katkı '{additive_id}' için uygulanacak doz belirlenemedi; CH4 etkisi None döndürüldü."
                    )
                elif effective_dose <= d_opt:  # type: ignore[operator]
                    ch4_pct = _interpolate_piecewise_ch4(
                        effective_dose,
                        d_min,  # type: ignore[arg-type]
                        d_opt,  # type: ignore[arg-type]
                        d_opt,  # type: ignore[arg-type]
                        e_min,  # type: ignore[arg-type]
                        e_opt,  # type: ignore[arg-type]
                        e_opt,  # type: ignore[arg-type]
                    )
                    doz_etki_modeli = SCENARIO_INTERPOLATION_MODEL
                else:
                    ch4_pct = e_opt
                    doz_etki_modeli = "sut_alt_grubu_referans_sabit_ust_doz_verisi_yetersiz"
                    uyarilar.append(
                        f"Asparagopsis süt alt grubu için {d_opt} mg CHBr3/kg KM üzerindeki doz-yanıt "
                        f"eğrisi doğrulanmadığından CH4 azaltımı %{e_opt} referans değerinde sabit tutuldu; "
                        "genel (süt+besi) havuz %63.0 üst değeri besi ağırlıklı olduğu için süt sığırına uygulanmadı."
                    )
            else:
                doz_etki_modeli = "etki_verisi_yetersiz"
                if is_zero_dose:
                    ch4_pct = 0.0
                else:
                    ch4_pct = None
                    missing_ch4_effect = True
                    uyarilar.append(
                        f"Katkı '{additive_id}' için süt alt grubu doz-etki referans noktaları eksik; "
                        "CH4 azaltımı hesaplanmadı (None)."
                    )
        else:
            e_min = _extract_finite_opt(uretim_block, "min")
            e_opt = _extract_finite_opt(uretim_block, "ort")
            e_max = _extract_finite_opt(uretim_block, "maks")
            if (
                additive_id == "esansiyel_yag_karisimlari_eo"
                and e_max is not None
                and e_opt is not None
            ):
                e_max = min(e_max, e_opt)
            has_all_refs = (
                d_min is not None
                and d_opt is not None
                and d_max is not None
                and e_min is not None
                and e_opt is not None
                and e_max is not None
                and 0.0 < d_min <= d_opt <= d_max
            )
            if has_all_refs:
                doz_etki_modeli = SCENARIO_INTERPOLATION_MODEL
                if is_zero_dose:
                    ch4_pct = 0.0
                elif effective_dose is not None:
                    ch4_pct = _interpolate_piecewise_ch4(
                        effective_dose,
                        d_min,  # type: ignore[arg-type]
                        d_opt,  # type: ignore[arg-type]
                        d_max,  # type: ignore[arg-type]
                        e_min,  # type: ignore[arg-type]
                        e_opt,  # type: ignore[arg-type]
                        e_max,  # type: ignore[arg-type]
                    )
                    if effective_dose > d_max:  # type: ignore[operator]
                        uyarilar.append(
                            f"Katkı '{additive_id}' dozu ({effective_dose}) önerilen maksimum "
                            f"dozun ({d_max}) üzerinde; ekstrapolasyon yapılmayıp %{e_max} tavanında sabitlendi."
                        )
                else:
                    ch4_pct = None
                    missing_ch4_effect = True
                    uyarilar.append(
                        f"Katkı '{additive_id}' için uygulanacak doz belirlenemedi; CH4 etkisi None döndürüldü."
                    )
            else:
                doz_etki_modeli = "etki_verisi_yetersiz"
                if is_zero_dose:
                    ch4_pct = 0.0
                else:
                    ch4_pct = None
                    missing_ch4_effect = True
                    uyarilar.append(
                        f"Katkı '{additive_id}' için doz-etki referans noktaları eksik; "
                        "CH4 azaltımı hesaplanmadı (None)."
                    )

        detail: dict[str, Any] = {
            "id": additive_id,
            "ad_tr": item["ad_tr"],
            "ana_grup_kodu": item["ana_grup_kodu"],
            "tr_ruhsatli": bool(item["tr_ruhsatli"]),
            "uygulanan_doz": effective_dose,
            "doz_bazi": doz_bazi,
            "referans_doz": ref_dose,
            "referans_maliyet_tl": ref_cost,
            "maliyet_dmi_carpani": dmi_scale,
            "maliyet_bazi": maliyet_bazi,
            "doz_etki_modeli": doz_etki_modeli,
        }
        if doz_etki_modeli == SCENARIO_INTERPOLATION_MODEL:
            detail["doz_etki_notu"] = SCENARIO_INTERPOLATION_NOTE
        if additive_id in validated_doses:
            detail["doz_ust_esik"] = validated_doses[additive_id][1]

        if additive_id == "asparagopsis_kirmizi_deniz_yosunu":
            dmi_delta_pct = 0.0 if is_zero_dose else -6.45
            milk_delta_pct = 0.0 if is_zero_dose else -4.60
            dmi_multiplier *= 1.0 + (dmi_delta_pct / 100.0)
            milk_multiplier *= 1.0 + (milk_delta_pct / 100.0)

            detail.update(
                {
                    "ch4_azalma_pct": ch4_pct,
                    "ch4_azalma_kaynak_notu": "Kebreab vd. (2025) süt sığırı alt grubu varsayılanı (genel havuz %47.3/%63.0 kullanılmaz).",
                    "gunluk_maliyet_tl": cost_tl,
                    "dmi_etki_pct": dmi_delta_pct,
                    "sut_etki_pct": milk_delta_pct,
                    "etkinlik_doz_araligi_mg_kg_km": safety["etkinlik_doz_araligi_mg_kg_km"],
                    "sut_sigiri_pratik_ust_sinir_mg_kg_km": safety.get(
                        "sut_sigiri_pratik_ust_sinir_mg_kg_km"
                    ),
                    "deneysel_yuksek_doz_uyari_esigi_mg_kg_km": safety[
                        "deneysel_yuksek_doz_uyari_esigi_mg_kg_km"
                    ],
                    "doz_yanit_platosu_mg_kg_km": safety["doz_yanit_platosu_mg_kg_km"],
                    "onayli_toksikolojik_ust_sinir": safety["onayli_toksikolojik_ust_sinir"],
                }
            )
            kirmizi_uyarilar.extend(
                [
                    "KIRMIZI UYARI — Bromoform (CHBr3) kalıntısı: Süt ve idrara geçiş ile rumen mukozası enflamasyonu riski (Muizelaar vd., 2021).",
                    "KIRMIZI UYARI — İyot üst sınırı: Toplam rasyon iyot düzeyi NASEM (2021) maksimum tolere edilebilir sınırı olan 50 mg/kg KM altında tutulmalıdır (Stefenoni vd., 2021).",
                    "KIRMIZI UYARI — Ruhsat yok: Türkiye (Tarım ve Orman Bakanlığı), AB (EFSA) ve ABD (FDA) süt sığırı ticari ruhsatı ve onaylı toksikolojik üst sınırı (null) bulunmamaktadır; yalnızca Ar-Ge simülasyonu amaçlıdır.",
                ]
            )

        elif additive_id == "kondanse_tanenler_ct":
            ct_rec_max = d_max if d_max is not None else 30.0
            if effective_dose is not None and effective_dose > ct_rec_max:
                doz_sinifi = "deneysel_yuksek_doz"
                uyarilar.append(
                    f"Önerilen maksimum {ct_rec_max:.1f} g CT/kg KM aşıldı; "
                    "deneysel yüksek doz simülasyonudur."
                )
            else:
                doz_sinifi = "onerilen_aralik"
            ct_detail_updates: dict[str, Any] = {
                "ch4_azalma_pct": ch4_pct,
                "gunluk_maliyet_tl": cost_tl,
                "tannin_cost_tier": tannin_cost_tier,
                "doz_sinifi": doz_sinifi,
                "aktif_madde_orani_referans": aktif_madde_orani_ref,
                "konsantre_ozut_erken_uyari_esigi_g_kg_km": safety[
                    "konsantre_ozut_erken_uyari_esigi_g_kg_km"
                ],
                "toplam_diyet_ct_yuksek_risk_gostergesi_g_kg_km": safety[
                    "toplam_diyet_ct_yuksek_risk_gostergesi_g_kg_km"
                ],
                "sinir_tipi": safety["sinir_tipi"],
            }
            if tannin_cost_tier == "ticari_karisim":
                ct_detail_updates["ticari_karisim_referans_maliyet_tl_gun"] = (
                    ticari_karisim_ref_cost
                )
                ct_detail_updates["ticari_karisim_referans_doz_urun_g_bas_gun"] = (
                    ticari_karisim_ref_dose
                )
            detail.update(ct_detail_updates)
            uyarilar.extend(
                [
                    "Konsantre tanen özütünde >12 g/kg KM üzerinde lif/OM sindirilebilirliği izlenmelidir (aktif CT/toplam özüt ayrımı zorunludur).",
                    "Toplam diyet >55 g CT/kg KM yüksek risk göstergesidir (DMI baskılanması ve sindirim depresyonu); CT ve HT (hidrolize olabilir tanen) ayrımı yapılmalıdır.",
                ]
            )

        elif additive_id == "esansiyel_yag_karisimlari_eo":
            milk_delta_pct = 0.0 if is_zero_dose else 3.6
            fpcm_delta_pct = 0.0 if is_zero_dose else 4.1
            milk_multiplier *= 1.0 + (milk_delta_pct / 100.0)
            yield_ref_pct = _extract_finite_opt(
                ch4_block.get("verim_g_kg_dmi_min_ort_maks", {}), "maks"
            )
            detail.update(
                {
                    "ch4_azalma_pct": ch4_pct,
                    "ch4_azalma_kaynak_notu": "Günlük CH4 üretimi ortalaması (%8.8, Belanche vd. 2020); CH4 verimi (%12.9) ile karıştırılmaz.",
                    "verim_g_kg_dmi_referans_pct": yield_ref_pct,
                    "verim_g_kg_dmi_referans_notu": (
                        "CH4 verimi (g/kg DMI) metriğine aittir; yalnızca bilgilendirme amaçlıdır, "
                        "günlük CH4 üretimi (g/baş/gün) hesabında kullanılmaz."
                    ),
                    "gunluk_maliyet_tl": cost_tl,
                    "sut_etki_pct": milk_delta_pct,
                    "fpcm_etki_pct": fpcm_delta_pct,
                    "sinir_tipi": safety["sinir_tipi"],
                }
            )
            uyarilar.append(
                "Standardize EO karışımlarında (ör. Agolin Ruminant) etki için >4 hafta adaptasyon süresi gerekir; pratik üst eşik 400 mg EO/kg KM'dir."
            )

        elif additive_id == "saccharomyces_cerevisiae_canli_maya":
            indirect_pct = (
                0.0 if is_zero_dose else float(ch4_block["yogunluk_sut_min_ort_maks"]["ort"])
            )
            if not is_zero_dose:
                dolayli_yogunluk_azalma_pct = max(dolayli_yogunluk_azalma_pct, indirect_pct)
                sara_ph_koruma = True
            used_cfu = (
                validated_live_yeast_cfu
                if validated_live_yeast_cfu is not None
                else float(safety.get("cfu_per_gram_referans", 1.0e10))
            )
            cfu_plateau = float(safety.get("pratik_etkinlik_platosu", 1.0e11))
            dinamik_ust_sinir_g = cfu_plateau / used_cfu
            if effective_dose is not None and effective_dose * used_cfu > cfu_plateau + 1e-6:
                raise ValueError(
                    f"Katkı '{additive_id}' ({item['ad_tr']}) için uygulanan doz "
                    f"({effective_dose} g/baş/gün, {effective_dose * used_cfu:.3e} CFU/baş/gün) "
                    f"dinamik üst sınırı ({dinamik_ust_sinir_g} g/baş/gün; 1.0e11 CFU/baş/gün) aşıyor."
                )
            upper_g_bas_gun = _extract_finite_opt(safety, "ust_sinir_degeri_g_bas_gun")
            detail.update(
                {
                    "ch4_azalma_pct": ch4_pct,
                    "dolayli_yogunluk_azalma_pct": indirect_pct,
                    "gunluk_maliyet_tl": cost_tl,
                    "uygulanan_doz_birimi": "g/baş/gün",
                    "kullanilan_cfu_per_gram": used_cfu,
                    "tahmini_cfu_bas_gun": (
                        effective_dose * used_cfu if effective_dose is not None else None
                    ),
                    "dinamik_ust_sinir_g_bas_gun": dinamik_ust_sinir_g,
                    "doz_ust_esik_g_bas_gun": upper_g_bas_gun,
                    "sara_ph_koruma": not is_zero_dose,
                    "rumen_ph_etkisi": "+0.03 birim pH, -0.9 mM laktat (Desnoyers vd., 2009)",
                    "pratik_etkinlik_platosu": safety["pratik_etkinlik_platosu"],
                }
            )
            uyarilar.append(
                "Canlı maya (S. cerevisiae) doğrudan günlük CH4 üretimini azaltmaz (%0.0); dolaylı emisyon yoğunluğu (-%3.5) ve SARA/pH koruma amacıyla raporlanmıştır."
            )

        elif additive_id == "cok_suslu_bakteriyel_probiyotikler_dfm":
            detail.update(
                {
                    "ch4_azalma_pct": ch4_pct,
                    "ch4_aralik_min_maks_pct": [
                        float(uretim_block["min"]),
                        float(uretim_block["maks"]),
                    ],
                    "kaynak_tipi": uretim_block["kaynak_tipi"],
                    "ncho_2024_cok_suslu_smd": dict(uretim_block["ncho_2024_cok_suslu_smd"]),
                    "ncho_2024_asetojen_propiyonat_smd": dict(
                        uretim_block["ncho_2024_asetojen_propiyonat_smd"]
                    ),
                    "gunluk_maliyet_tl": cost_tl,
                    "doz_ust_esik_cfu_bas_gun": _extract_finite_opt(safety, "ust_sinir_degeri"),
                    "pratik_etkinlik_platosu": safety["pratik_etkinlik_platosu"],
                }
            )
            uyarilar.append(
                "DFM yüzde azaltımı (%8.5) SMD dönüşümü değil seçilmiş in vivo çalışma aralığıdır (Vyas 2014a,b; Jia 2022); Ncho (2024) SMD (-0.36) ayrıca raporlanmıştır. AMR gen negatif suş zorunludur."
            )

        if ch4_pct is not None:
            reduction_fracs.append(ch4_pct / 100.0)
        if cost_tl is not None:
            toplam_katki_maliyeti_acc += cost_tl
        katki_detaylari.append(detail)

    if missing_ch4_effect:
        net_ch4_azalma_pct: float | None = None
        yeni_ch4_g_day: float | None = None
        azaltilan_ch4_g_day: float | None = None
    else:
        remaining_frac = math.prod(1.0 - r for r in reduction_fracs) if reduction_fracs else 1.0
        net_ch4_azalma_pct = (1.0 - remaining_frac) * 100.0
        yeni_ch4_g_day = base_ch4 * remaining_frac
        azaltilan_ch4_g_day = base_ch4 - yeni_ch4_g_day

    base_feed_cost_tl = float(ration_stats.get("maliyet_tl_gun", 0.0))
    if missing_cost:
        toplam_katki_maliyeti_tl_gun: float | None = None
        toplam_gunluk_maliyet_tl_gun: float | None = None
    else:
        toplam_katki_maliyeti_tl_gun = toplam_katki_maliyeti_acc
        toplam_gunluk_maliyet_tl_gun = base_feed_cost_tl + toplam_katki_maliyeti_acc

    if len(ids) >= 2:
        dogrulama_durumu = str(rule["dogrulama_durumu"])
    elif len(ids) == 1:
        dogrulama_durumu = "tekil_katki_meta_analiz_referansi"
    else:
        dogrulama_durumu = "katki_secilmedi"

    dmi_etki_pct = (dmi_multiplier - 1.0) * 100.0
    sut_etki_pct = (milk_multiplier - 1.0) * 100.0

    return {
        "mode": mode,
        "selected_ids": ids,
        "base_ch4_g_day": base_ch4,
        "net_ch4_azalma_pct": net_ch4_azalma_pct,
        "yeni_ch4_g_day": yeni_ch4_g_day,
        "azaltilan_ch4_g_day": azaltilan_ch4_g_day,
        "dolayli_yogunluk_azalma_pct": dolayli_yogunluk_azalma_pct,
        "toplam_katki_maliyeti_tl_gun": toplam_katki_maliyeti_tl_gun,
        "toplam_gunluk_maliyet_tl_gun": toplam_gunluk_maliyet_tl_gun,
        "performans_etkisi": {
            "dmi_etki_pct": dmi_etki_pct,
            "sut_etki_pct": sut_etki_pct,
            "tahmini_yeni_dmi_kg": base_dmi_kg * dmi_multiplier,
            "tahmini_yeni_sut_L": animal_profile.milk_L * milk_multiplier,
        },
        "sara_ph_koruma": sara_ph_koruma,
        "dogrulama_durumu": dogrulama_durumu,
        "katki_detaylari": katki_detaylari,
        "kirmizi_uyarilar": kirmizi_uyarilar,
        "uyarilar": uyarilar,
    }


def calculate_herd_impact(
    base_ch4_g_day: float | None,
    mitigated_ch4_g_day: float | None,
    extra_feed_cost_tl_head: float = 0.0,
    additive_cost_tl_head: float | None = 0.0,
    herd_size: int = 100,
    days_per_year: int = 365,
    gwp100_ch4: float = 27.2,
    milk_loss_pct: float = 0.0,
    base_milk_L_day: float = 30.0,
    milk_price_tl_L: float = 17.5,
    dmi_change_pct: float = 0.0,
    base_feed_cost_tl_head: float = 0.0,
) -> dict[str, float | int | list[str] | None]:
    """Scale per-head CH4 reduction, additive/feed cost, and milk/DMI economics to herd level."""
    base_ch4 = (
        None
        if base_ch4_g_day is None
        else _require_finite_float(base_ch4_g_day, "base_ch4_g_day")
    )
    mitigated_ch4 = (
        None
        if mitigated_ch4_g_day is None
        else _require_finite_float(mitigated_ch4_g_day, "mitigated_ch4_g_day")
    )
    extra_feed = _require_finite_float(extra_feed_cost_tl_head, "extra_feed_cost_tl_head")
    add_cost = (
        None
        if additive_cost_tl_head is None
        else _require_finite_float(additive_cost_tl_head, "additive_cost_tl_head")
    )
    gwp = _require_finite_float(gwp100_ch4, "gwp100_ch4")
    milk_loss = _require_finite_float(milk_loss_pct, "milk_loss_pct")
    base_milk = _require_finite_float(base_milk_L_day, "base_milk_L_day")
    milk_price = _require_finite_float(milk_price_tl_L, "milk_price_tl_L")
    dmi_change = _require_finite_float(dmi_change_pct, "dmi_change_pct")
    base_feed_cost = _require_finite_float(base_feed_cost_tl_head, "base_feed_cost_tl_head")

    for name, val in (
        ("base_ch4_g_day", base_ch4),
        ("mitigated_ch4_g_day", mitigated_ch4),
        ("extra_feed_cost_tl_head", extra_feed),
        ("additive_cost_tl_head", add_cost),
        ("base_milk_L_day", base_milk),
        ("milk_price_tl_L", milk_price),
        ("base_feed_cost_tl_head", base_feed_cost),
    ):
        if val is not None and val < 0.0:
            raise ValueError(f"{name} negatif olamaz, verilen: {val}")

    if gwp <= 0.0:
        raise ValueError(f"gwp100_ch4 pozitif olmalıdır, verilen: {gwp}")
    if not (-100.0 <= milk_loss <= 100.0):
        raise ValueError(f"milk_loss_pct [-100.0, 100.0] aralığında olmalıdır, verilen: {milk_loss}")
    if not (-100.0 <= dmi_change <= 100.0):
        raise ValueError(f"dmi_change_pct [-100.0, 100.0] aralığında olmalıdır, verilen: {dmi_change}")

    n_cows = _require_positive_int(herd_size, "herd_size")
    n_days = _require_positive_int(days_per_year, "days_per_year")

    uyarilar: list[str] = []

    gunluk_dmi_yem_etkisi_bas_tl = base_feed_cost * (dmi_change / 100.0)
    gunluk_sut_kaybi_L_bas = base_milk * (milk_loss / 100.0)
    gunluk_sut_gelir_kaybi_bas_tl = gunluk_sut_kaybi_L_bas * milk_price

    if add_cost is None:
        gunluk_ek_maliyet_bas_tl: float | None = None
        gunluk_ek_maliyet_suru_tl: float | None = None
        yillik_ek_maliyet_suru_tl: float | None = None
        gunluk_net_ekonomik_maliyet_bas_tl: float | None = None
        gunluk_net_ekonomik_maliyet_suru_tl: float | None = None
        yillik_net_ekonomik_maliyet_suru_tl: float | None = None
        uyarilar.append(
            "katki_maliyeti_bilinmiyor_kismi_ekonomi_hesaplandi: Katkı maliyeti None olduğundan "
            "toplam ek ve net maliyet alanları None döndürüldü; DMI yem etkisi ve süt geliri kaybı korundu."
        )
    else:
        gunluk_ek_maliyet_bas_tl = extra_feed + add_cost
        gunluk_ek_maliyet_suru_tl = gunluk_ek_maliyet_bas_tl * n_cows
        yillik_ek_maliyet_suru_tl = gunluk_ek_maliyet_suru_tl * n_days
        gunluk_net_ekonomik_maliyet_bas_tl = (
            extra_feed + add_cost + gunluk_dmi_yem_etkisi_bas_tl + gunluk_sut_gelir_kaybi_bas_tl
        )
        gunluk_net_ekonomik_maliyet_suru_tl = gunluk_net_ekonomik_maliyet_bas_tl * n_cows
        yillik_net_ekonomik_maliyet_suru_tl = gunluk_net_ekonomik_maliyet_suru_tl * n_days

    if base_ch4 is None or mitigated_ch4 is None:
        azaltilan_ch4_g_bas_gun: float | None = None
        yillik_azaltilan_ch4_kg_suru: float | None = None
        yillik_azaltilan_ton_co2e: float | None = None
        basabas_karbon_fiyati_tl_ton_co2e: float | None = None
        net_basabas_karbon_fiyati_tl_ton_co2e: float | None = None
        uyarilar.append(
            "metan_etkisi_bilinmiyor_kismi_ekonomi_hesaplandi: Metan azaltımı bilinmediğinden "
            "yalnızca maliyet, DMI yem etkisi ve süt geliri ekonomisi hesaplandı; "
            "CO2e azaltımı ve başabaş karbon fiyatı None döndürüldü."
        )
    else:
        azaltilan_ch4_g_bas_gun = base_ch4 - mitigated_ch4
        yillik_azaltilan_ch4_kg_suru = (azaltilan_ch4_g_bas_gun / 1000.0) * n_cows * n_days
        yillik_azaltilan_ton_co2e = (yillik_azaltilan_ch4_kg_suru * gwp) / 1000.0
        basabas_karbon_fiyati_tl_ton_co2e = (
            (yillik_ek_maliyet_suru_tl / yillik_azaltilan_ton_co2e)
            if (yillik_azaltilan_ton_co2e > 0.0 and yillik_ek_maliyet_suru_tl is not None)
            else None
        )
        net_basabas_karbon_fiyati_tl_ton_co2e = (
            (yillik_net_ekonomik_maliyet_suru_tl / yillik_azaltilan_ton_co2e)
            if (yillik_azaltilan_ton_co2e > 0.0 and yillik_net_ekonomik_maliyet_suru_tl is not None)
            else None
        )

    return {
        "herd_size": n_cows,
        "days_per_year": n_days,
        "gwp100_ch4": gwp,
        "azaltilan_ch4_g_bas_gun": azaltilan_ch4_g_bas_gun,
        "yillik_azaltilan_ch4_kg_suru": yillik_azaltilan_ch4_kg_suru,
        "yillik_azaltilan_ton_co2e": yillik_azaltilan_ton_co2e,
        "gunluk_ek_maliyet_bas_tl": gunluk_ek_maliyet_bas_tl,
        "gunluk_ek_maliyet_suru_tl": gunluk_ek_maliyet_suru_tl,
        "yillik_ek_maliyet_suru_tl": yillik_ek_maliyet_suru_tl,
        "basabas_karbon_fiyati_tl_ton_co2e": basabas_karbon_fiyati_tl_ton_co2e,
        "gunluk_dmi_yem_etkisi_bas_tl": gunluk_dmi_yem_etkisi_bas_tl,
        "gunluk_sut_kaybi_L_bas": gunluk_sut_kaybi_L_bas,
        "gunluk_sut_gelir_kaybi_bas_tl": gunluk_sut_gelir_kaybi_bas_tl,
        "gunluk_net_ekonomik_maliyet_bas_tl": gunluk_net_ekonomik_maliyet_bas_tl,
        "gunluk_net_ekonomik_maliyet_suru_tl": gunluk_net_ekonomik_maliyet_suru_tl,
        "yillik_net_ekonomik_maliyet_suru_tl": yillik_net_ekonomik_maliyet_suru_tl,
        "net_basabas_karbon_fiyati_tl_ton_co2e": net_basabas_karbon_fiyati_tl_ton_co2e,
        "uyarilar": uyarilar,
    }


def evaluate_additive_herd_scenario(
    base_ch4_g_day: float,
    ration_stats: Mapping[str, Any],
    animal_profile: AnimalProfile,
    selected_ids: Sequence[str],
    mode: str = "tr_saha",
    custom_doses: Mapping[str, float] | None = None,
    tannin_cost_tier: str = "saf_ozut",
    herd_size: int = 100,
    milk_price_tl_L: float = 17.5,
    additives_data: Mapping[str, Any] | None = None,
    extra_feed_cost_tl_head: float = 0.0,
    days_per_year: int = 365,
    gwp100_ch4: float = 27.2,
    live_yeast_cfu_per_gram: float | None = None,
) -> dict[str, Any]:
    """Run additive simulation and automatically bridge DMI/milk/CH4 effects to herd economics."""
    additive_result = apply_additives(
        base_ch4_g_day=base_ch4_g_day,
        ration_stats=ration_stats,
        animal_profile=animal_profile,
        selected_ids=selected_ids,
        mode=mode,
        tannin_cost_tier=tannin_cost_tier,
        additives_data=additives_data,
        custom_doses=custom_doses,
        live_yeast_cfu_per_gram=live_yeast_cfu_per_gram,
    )

    yeni_ch4 = additive_result["yeni_ch4_g_day"]
    katki_maliyet = additive_result["toplam_katki_maliyeti_tl_gun"]
    perf = additive_result["performans_etkisi"]

    suru_ekonomisi = calculate_herd_impact(
        base_ch4_g_day=base_ch4_g_day,
        mitigated_ch4_g_day=None if yeni_ch4 is None else float(yeni_ch4),
        extra_feed_cost_tl_head=extra_feed_cost_tl_head,
        additive_cost_tl_head=None if katki_maliyet is None else float(katki_maliyet),
        herd_size=herd_size,
        days_per_year=days_per_year,
        gwp100_ch4=gwp100_ch4,
        milk_loss_pct=-float(perf["sut_etki_pct"]),
        base_milk_L_day=animal_profile.milk_L,
        milk_price_tl_L=milk_price_tl_L,
        dmi_change_pct=float(perf["dmi_etki_pct"]),
        base_feed_cost_tl_head=float(ration_stats.get("maliyet_tl_gun", 0.0)),
    )

    return {
        "katki_sonucu": additive_result,
        "suru_ekonomisi": suru_ekonomisi,
    }

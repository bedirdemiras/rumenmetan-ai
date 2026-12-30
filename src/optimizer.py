"""Multi-objective HiGHS LP ration optimizer and 3-tier veterinary scorecard (v1.2.1)."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from .methane_engine import (
    AnimalProfile,
    calculate_animal_requirements,
    evaluate_ration_nutrients,
    predict_enteric_methane,
)

DEFAULT_TOL = 1e-6


def _require_finite_param(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} sayısal olmalıdır, verilen: {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} sonlu bir sayı olmalıdır (NaN/inf yasak), verilen: {value!r}")
    return fval


def _resolve_dynamic_bounds(
    animal_profile: AnimalProfile,
    constraints: Mapping[str, Any],
    safety_margin_pct: float = 0.0,
) -> dict[str, Any]:
    """Derive dynamic animal energy/DMI bounds and apply optional safety margins."""
    rk = constraints["rasyon_kisitlari"]
    mm = constraints["makro_ve_iz_mineral_sinirlari"]
    ref_reqs = constraints["referans_hayvan"]["hesaplanan_gereksinimler"]
    reqs = calculate_animal_requirements(animal_profile)

    nel_ref = float(ref_reqs["nel_toplam_mcal_gun_nasem_2021"])
    me_ref = float(ref_reqs["me_toplam_mcal_gun_nasem_2021"])
    dmi_ref = float(ref_reqs["dmi_tahmini_kg_gun_nasem_2021"])

    nel_scale = reqs["nel_total_mcal"] / nel_ref
    me_scale = reqs["me_total_mcal"] / me_ref
    dmi_scale = reqs["dmi_nasem_kg"] / dmi_ref

    margin = safety_margin_pct / 100.0

    return {
        "reqs": reqs,
        "dmi_kg": (
            float(rk["dmi_kg_gun"]["min"]) * dmi_scale * (1.0 + margin),
            float(rk["dmi_kg_gun"]["maks"]) * dmi_scale,
        ),
        "nel_mcal": (
            reqs["nel_total_mcal"] * (1.0 + margin),
            float(rk["nel_gunluk_mcal"]["maks"]) * nel_scale,
        ),
        "me_mcal": (
            reqs["me_total_mcal"] * (1.0 + margin),
            float(rk["me_gunluk_mcal"]["maks"]) * me_scale,
        ),
        "hp_pct": (
            float(rk["ham_protein_hp_yuzde_km"]["min"]) * (1.0 + margin),
            float(rk["ham_protein_hp_yuzde_km"]["maks"]),
        ),
        "ndf_pct": (
            float(rk["toplam_ndf_yuzde_km"]["min"]),
            float(rk["toplam_ndf_yuzde_km"]["maks"]),
        ),
        "fndf_pct": (
            float(rk["kaba_yem_ndf_fndf_yuzde_km"]["min"]),
            float(rk["kaba_yem_ndf_fndf_yuzde_km"]["maks"]),
        ),
        "adf_pct": (
            float(rk["adf_yuzde_km"]["min"]),
            float(rk["adf_yuzde_km"]["maks"]),
        ),
        "pendf_1_18_pct": (
            float(rk["pendf_1_18_yuzde_km"]["min"]),
            float(rk["pendf_1_18_yuzde_km"]["maks"]),
        ),
        "pendf_8_mm_pct": (
            float(rk["pendf_8_mm_yuzde_km"]["min"]),
            float(rk["pendf_8_mm_yuzde_km"]["maks"]),
        ),
        "nisasta_pct": (
            float(rk["nisasta_yuzde_km"]["min"]),
            float(rk["nisasta_yuzde_km"]["maks"]) * (1.0 - margin),
        ),
        "nfc_pct": (
            float(rk["nfc_yuzde_km"]["min"]),
            float(rk["nfc_yuzde_km"]["maks"]),
        ),
        "ee_pct": (
            float(rk["ham_yag_ee_yuzde_km"]["min"]),
            float(rk["ham_yag_ee_yuzde_km"]["maks"]),
        ),
        "kaba_yem_orani_pct": (
            float(rk["kaba_yem_orani_yuzde_km"]["min"]),
            float(rk["kaba_yem_orani_yuzde_km"]["maks"]),
        ),
        "ca_pct": (
            float(mm["kalsiyum_ca_yuzde_km"]["min"]),
            float(mm["kalsiyum_ca_yuzde_km"]["maks"]),
        ),
        "p_pct": (
            float(mm["fosfor_p_yuzde_km"]["min"]),
            float(mm["fosfor_p_yuzde_km"]["maks"]),
        ),
        "ca_p_orani": (
            float(mm["ca_p_orani"]["min"]),
            float(mm["ca_p_orani"]["maks"]),
        ),
    }


def _format_turkish_solver_failure(status: int, solver_message: str) -> str:
    if status == 2:
        return (
            "Uygun (feasible) rasyon çözümü bulunamadı: mevcut hayvan gereksinimleri, "
            "güvenlik payı (safety_margin_pct) veya kısıt aralıkları eldeki yem hammaddeleriyle "
            "eş zamanlı sağlanamıyor. Kısıtları, güvenlik payını veya yem listesini gözden geçiriniz."
        )
    return (
        f"Optimizasyon çözücüsü uygun bir çözüme ulaşamadı (durum kodu: {status}). "
        f"Teknik mesaj: {solver_message}"
    )


def optimize_ration(
    animal_profile: AnimalProfile,
    feeds_df: pd.DataFrame,
    constraints: Mapping[str, Any],
    alpha: float = 0.0,
    safety_margin_pct: float = 0.0,
) -> dict[str, Any]:
    """Solve a cost vs. basal-methane LP ration optimization via SciPy HiGHS."""
    alpha_val = _require_finite_param(alpha, "alpha")
    if not (0.0 <= alpha_val <= 1.0):
        raise ValueError(f"alpha [0.0, 1.0] aralığında olmalıdır, verilen: {alpha}")

    margin_val = _require_finite_param(safety_margin_pct, "safety_margin_pct")
    if margin_val < 0.0:
        raise ValueError(
            f"safety_margin_pct negatif olamaz, verilen: {safety_margin_pct}"
        )

    bounds_info = _resolve_dynamic_bounds(
        animal_profile=animal_profile,
        constraints=constraints,
        safety_margin_pct=margin_val,
    )
    caps = constraints["hammadde_pratik_ust_sinirlari_kg_km_gun"]

    names = feeds_df["yem_adi"].astype(str).tolist()
    n = len(names)
    tur = feeds_df["tur"].astype(str).tolist()
    km = feeds_df["km_yuzde"].to_numpy(dtype=float)
    hp = feeds_df["hp_yuzde_km"].to_numpy(dtype=float)
    ndf = feeds_df["ndf_yuzde_km"].to_numpy(dtype=float)
    adf = feeds_df["adf_yuzde_km"].to_numpy(dtype=float)
    nisasta = feeds_df["nisasta_yuzde_km"].to_numpy(dtype=float)
    nfc = feeds_df["nfc_yuzde_km"].to_numpy(dtype=float)
    ee = feeds_df["yag_ee_yuzde_km"].to_numpy(dtype=float)
    me = feeds_df["me_mcal_kg_km"].to_numpy(dtype=float)
    nel = feeds_df["nel_mcal_kg_km"].to_numpy(dtype=float)
    fiyat_yas = feeds_df["fiyat_tl_kg_yas"].to_numpy(dtype=float)
    pef1 = feeds_df["pef_1_18"].to_numpy(dtype=float)
    pef8 = feeds_df["pef_8_mm"].to_numpy(dtype=float)
    ca = feeds_df["ca_yuzde_km"].to_numpy(dtype=float)
    p = feeds_df["p_yuzde_km"].to_numpy(dtype=float)

    is_kaba = np.array([1.0 if t == "kaba" else 0.0 for t in tur], dtype=float)
    fndf = ndf * is_kaba
    pendf1 = ndf * pef1
    pendf8 = ndf * pef8

    a_rows: list[np.ndarray] = []
    b_vals: list[float] = []

    def add_total(vec: np.ndarray, lo: float, hi: float) -> None:
        a_rows.append(-vec)
        b_vals.append(-lo)
        a_rows.append(vec)
        b_vals.append(hi)

    def add_pct(vec: np.ndarray, lo: float, hi: float) -> None:
        a_rows.append(lo - vec)
        b_vals.append(0.0)
        a_rows.append(vec - hi)
        b_vals.append(0.0)

    _constraint_json_keys: dict[str, str] = {
        "dmi_kg": "dmi_kg_gun",
        "nel_mcal": "nel_gunluk_mcal",
        "me_mcal": "me_gunluk_mcal",
        "hp_pct": "ham_protein_hp_yuzde_km",
        "ndf_pct": "toplam_ndf_yuzde_km",
        "fndf_pct": "kaba_yem_ndf_fndf_yuzde_km",
        "adf_pct": "adf_yuzde_km",
        "pendf_1_18_pct": "pendf_1_18_yuzde_km",
        "pendf_8_mm_pct": "pendf_8_mm_yuzde_km",
        "nisasta_pct": "nisasta_yuzde_km",
        "nfc_pct": "nfc_yuzde_km",
        "ee_pct": "ham_yag_ee_yuzde_km",
        "kaba_yem_orani_pct": "kaba_yem_orani_yuzde_km",
    }
    rk = constraints["rasyon_kisitlari"]
    esnetilen_kisitlar: list[str] = []

    def is_hard_constraint(key: str) -> bool:
        json_key = _constraint_json_keys.get(key)
        if json_key is None:
            return True
        return bool(rk[json_key].get("sert_kisit", True))

    total_specs: list[tuple[str, np.ndarray]] = [
        ("dmi_kg", np.ones(n, dtype=float)),
        ("nel_mcal", nel),
        ("me_mcal", me),
    ]
    for key, vec in total_specs:
        if is_hard_constraint(key):
            add_total(vec, *bounds_info[key])
        else:
            esnetilen_kisitlar.append(key)

    if (
        "dmi_kg" in esnetilen_kisitlar
        and "nel_mcal" in esnetilen_kisitlar
        and "me_mcal" in esnetilen_kisitlar
    ):
        a_rows.append(-np.ones(n, dtype=float))
        b_vals.append(-1e-3)

    pct_specs: list[tuple[str, np.ndarray]] = [
        ("hp_pct", hp),
        ("ndf_pct", ndf),
        ("fndf_pct", fndf),
        ("adf_pct", adf),
        ("pendf_1_18_pct", pendf1),
        ("pendf_8_mm_pct", pendf8),
        ("nisasta_pct", nisasta),
        ("nfc_pct", nfc),
        ("ee_pct", ee),
        ("kaba_yem_orani_pct", is_kaba * 100.0),
        ("ca_pct", ca),
        ("p_pct", p),
    ]
    for key, vec in pct_specs:
        if is_hard_constraint(key):
            add_pct(vec, *bounds_info[key])
        else:
            esnetilen_kisitlar.append(key)

    ca_p_min, ca_p_max = bounds_info["ca_p_orani"]
    a_rows.append(ca_p_min * p - ca)
    b_vals.append(0.0)
    a_rows.append(ca - ca_p_max * p)
    b_vals.append(0.0)

    a_ub = np.vstack(a_rows)
    b_ub = np.array(b_vals, dtype=float)
    var_bounds = [
        (0.0, float(caps[nm]["maks_kg_km_gun"]) if nm in caps else None)
        for nm in names
    ]

    # Objective vectors (cost per kg DM; linearized Niu Eq 23 CH4 coefficients)
    c_cost = fiyat_yas / (km / 100.0)
    dmi_ref = float(bounds_info["reqs"]["dmi_nasem_kg"])
    c_ch4 = 13.0 + 2.8 * (ndf / dmi_ref) - 10.9 * (ee / dmi_ref)

    if alpha_val == 0.0:
        res = linprog(c_cost, A_ub=a_ub, b_ub=b_ub, bounds=var_bounds, method="highs")
    elif alpha_val == 1.0:
        res = linprog(c_ch4, A_ub=a_ub, b_ub=b_ub, bounds=var_bounds, method="highs")
    else:
        res_cost = linprog(c_cost, A_ub=a_ub, b_ub=b_ub, bounds=var_bounds, method="highs")
        res_ch4 = linprog(c_ch4, A_ub=a_ub, b_ub=b_ub, bounds=var_bounds, method="highs")
        if not (res_cost.success and res_ch4.success):
            res = res_cost if not res_cost.success else res_ch4
        else:
            cost_span = max(float(c_cost @ res_ch4.x - c_cost @ res_cost.x), 1e-6)
            ch4_span = max(float(c_ch4 @ res_cost.x - c_ch4 @ res_ch4.x), 1e-6)
            c_obj = (1.0 - alpha_val) * (c_cost / cost_span) + alpha_val * (c_ch4 / ch4_span)
            res = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, bounds=var_bounds, method="highs")

    applied_bounds = {k: v for k, v in bounds_info.items() if k != "reqs"}

    if not res.success or res.x is None:
        solver_msg = str(res.message)
        return {
            "feasible": False,
            "status": int(res.status),
            "message": _format_turkish_solver_failure(int(res.status), solver_msg),
            "solver_message": solver_msg,
            "alpha": alpha_val,
            "safety_margin_pct": margin_val,
            "applied_bounds": applied_bounds,
            "esnetilen_kisitlar": esnetilen_kisitlar,
            "ration_km": {},
            "ration_stats": None,
            "methane": None,
            "scorecard": None,
        }

    x_clean = np.where(res.x < 1e-9, 0.0, res.x)
    ration_km = {name: float(qty) for name, qty in zip(names, x_clean)}
    ration_stats = evaluate_ration_nutrients(
        ration_km=ration_km,
        feeds_df=feeds_df,
        milk_L=animal_profile.milk_L,
    )
    methane = predict_enteric_methane(ration_stats=ration_stats, animal_profile=animal_profile)
    scorecard = evaluate_three_tier_scorecard(
        ration_stats=ration_stats,
        constraints=constraints,
        animal_profile=animal_profile,
        ration_km=ration_km,
        safety_margin_pct=margin_val,
    )

    return {
        "feasible": True,
        "status": int(res.status),
        "message": str(res.message),
        "solver_message": str(res.message),
        "alpha": alpha_val,
        "safety_margin_pct": margin_val,
        "applied_bounds": applied_bounds,
        "esnetilen_kisitlar": esnetilen_kisitlar,
        "ration_km": ration_km,
        "ration_stats": ration_stats,
        "methane": methane,
        "scorecard": scorecard,
    }


def evaluate_three_tier_scorecard(
    ration_stats: Mapping[str, Any],
    constraints: Mapping[str, Any],
    animal_profile: AnimalProfile | None = None,
    ration_km: Mapping[str, float] | None = None,
    tol: float = DEFAULT_TOL,
    safety_margin_pct: float = 0.0,
) -> dict[str, Any]:
    """Evaluate a ration across hard constraints, nutrition targets, and clinical risks."""
    margin_val = _require_finite_param(safety_margin_pct, "safety_margin_pct")
    if margin_val < 0.0:
        raise ValueError(
            f"safety_margin_pct negatif olamaz, verilen: {safety_margin_pct}"
        )
    profile = animal_profile if animal_profile is not None else AnimalProfile()
    bounds = _resolve_dynamic_bounds(profile, constraints, safety_margin_pct=margin_val)
    reqs = bounds["reqs"]
    rk = constraints["rasyon_kisitlari"]
    mm = constraints["makro_ve_iz_mineral_sinirlari"]
    caps = constraints["hammadde_pratik_ust_sinirlari_kg_km_gun"]

    constraint_json_keys: dict[str, str] = {
        "dmi_kg": "dmi_kg_gun",
        "nel_mcal": "nel_gunluk_mcal",
        "me_mcal": "me_gunluk_mcal",
        "hp_pct": "ham_protein_hp_yuzde_km",
        "ndf_pct": "toplam_ndf_yuzde_km",
        "fndf_pct": "kaba_yem_ndf_fndf_yuzde_km",
        "adf_pct": "adf_yuzde_km",
        "pendf_1_18_pct": "pendf_1_18_yuzde_km",
        "pendf_8_mm_pct": "pendf_8_mm_yuzde_km",
        "nisasta_pct": "nisasta_yuzde_km",
        "nfc_pct": "nfc_yuzde_km",
        "ee_pct": "ham_yag_ee_yuzde_km",
        "kaba_yem_orani_pct": "kaba_yem_orani_yuzde_km",
    }

    # Tier 1: Hard constraints (16 ration/mineral bounds + optional 5 feed caps)
    hard_specs: list[tuple[str, str, str]] = [
        ("dmi_kg", "dmi_kg", "kg KM/gün"),
        ("nel_mcal", "nel_mcal", "Mcal/gün"),
        ("me_mcal", "me_mcal", "Mcal/gün"),
        ("hp_pct", "hp_pct", "% KM"),
        ("ndf_pct", "ndf_pct", "% KM"),
        ("fndf_pct", "fndf_pct", "% KM"),
        ("adf_pct", "adf_pct", "% KM"),
        ("pendf_1_18_pct", "pendf_1_18_pct", "% KM"),
        ("pendf_8_mm_pct", "pendf_8_mm_pct", "% KM"),
        ("nisasta_pct", "nisasta_pct", "% KM"),
        ("nfc_pct", "nfc_pct", "% KM"),
        ("ee_pct", "ee_pct", "% KM"),
        ("kaba_yem_orani_pct", "kaba_yem_orani_pct", "% KM"),
        ("ca_pct", "ca_pct", "% KM"),
        ("p_pct", "p_pct", "% KM"),
        ("ca_p_orani", "ca_p_orani", "oran"),
    ]

    sert_kisitlar: dict[str, dict[str, Any]] = {}
    kalan_kisitlar: list[str] = []

    for key, stat_key, unit in hard_specs:
        value = float(ration_stats[stat_key])
        lo, hi = bounds[key]
        json_key = constraint_json_keys.get(key)
        is_hard = bool(rk[json_key].get("sert_kisit", True)) if json_key is not None else True
        if not is_hard:
            durum = "Esnetildi"
        else:
            passed = (lo - tol) <= value <= (hi + tol)
            durum = "Geçti" if passed else "Kaldı"
            if not passed:
                kalan_kisitlar.append(key)
        sert_kisitlar[key] = {
            "deger": value,
            "min": lo,
            "maks": hi,
            "birim": unit,
            "sert_kisit": is_hard,
            "durum": durum,
        }

    if ration_km is not None:
        for feed_name, cap_info in caps.items():
            cap_max = float(cap_info["maks_kg_km_gun"])
            qty = float(ration_km.get(feed_name, 0.0))
            passed = qty <= (cap_max + tol)
            cap_key = f"ust_sinir::{feed_name}"
            sert_kisitlar[cap_key] = {
                "deger": qty,
                "min": 0.0,
                "maks": cap_max,
                "birim": "kg KM/gün",
                "sert_kisit": True,
                "durum": "Geçti" if passed else "Kaldı",
            }
            if not passed:
                kalan_kisitlar.append(cap_key)

    # Tier 2: Target nutrition ranges (16 targets including dmi, peNDF, Ca, P)
    dmi_hedef = float(reqs["dmi_nasem_kg"])
    dmi_t_min = max(bounds["dmi_kg"][0], dmi_hedef * 0.95)
    dmi_t_max = min(bounds["dmi_kg"][1], dmi_hedef * 1.05)

    target_specs: list[tuple[str, str, float, float, str, dict[str, float]]] = [
        ("dmi_kg", "dmi_kg", dmi_t_min, dmi_t_max, "kg KM/gün", {"hedef": dmi_hedef}),
        (
            "hp_pct",
            "hp_pct",
            float(rk["ham_protein_hp_yuzde_km"]["hedef_min"]),
            float(rk["ham_protein_hp_yuzde_km"]["hedef_maks"]),
            "% KM",
            {},
        ),
        (
            "ndf_pct",
            "ndf_pct",
            float(rk["toplam_ndf_yuzde_km"]["hedef_min"]),
            float(rk["toplam_ndf_yuzde_km"]["hedef_maks"]),
            "% KM",
            {},
        ),
        (
            "fndf_pct",
            "fndf_pct",
            float(rk["kaba_yem_ndf_fndf_yuzde_km"]["hedef_min"]),
            float(rk["kaba_yem_ndf_fndf_yuzde_km"]["hedef_maks"]),
            "% KM",
            {},
        ),
        (
            "adf_pct",
            "adf_pct",
            float(rk["adf_yuzde_km"]["hedef_min"]),
            float(rk["adf_yuzde_km"]["hedef_maks"]),
            "% KM",
            {},
        ),
        (
            "pendf_1_18_pct",
            "pendf_1_18_pct",
            float(rk["pendf_1_18_yuzde_km"]["min"]),
            float(rk["pendf_1_18_yuzde_km"]["maks"]),
            "% KM",
            {"hedef_optimal": float(rk["pendf_1_18_yuzde_km"]["hedef_optimal"])},
        ),
        (
            "pendf_8_mm_pct",
            "pendf_8_mm_pct",
            float(rk["pendf_8_mm_yuzde_km"]["min"]),
            float(rk["pendf_8_mm_yuzde_km"]["maks"]),
            "% KM",
            {"hedef_optimal": float(rk["pendf_8_mm_yuzde_km"]["hedef_optimal"])},
        ),
        (
            "nisasta_pct",
            "nisasta_pct",
            float(rk["nisasta_yuzde_km"]["hedef_min"]),
            float(rk["nisasta_yuzde_km"]["hedef_maks"]),
            "% KM",
            {},
        ),
        (
            "nfc_pct",
            "nfc_pct",
            float(rk["nfc_yuzde_km"]["hedef_min"]),
            float(rk["nfc_yuzde_km"]["hedef_maks"]),
            "% KM",
            {},
        ),
        (
            "ee_pct",
            "ee_pct",
            float(rk["ham_yag_ee_yuzde_km"]["hedef_min"]),
            float(rk["ham_yag_ee_yuzde_km"]["hedef_maks"]),
            "% KM",
            {},
        ),
        (
            "nel_mcal",
            "nel_mcal",
            float(rk["nel_gunluk_mcal"]["hedef_min"])
            * (bounds["nel_mcal"][0] / float(rk["nel_gunluk_mcal"]["min"])),
            float(rk["nel_gunluk_mcal"]["hedef_maks"])
            * (bounds["nel_mcal"][0] / float(rk["nel_gunluk_mcal"]["min"])),
            "Mcal/gün",
            {},
        ),
        (
            "me_mcal",
            "me_mcal",
            float(rk["me_gunluk_mcal"]["hedef_min"])
            * (bounds["me_mcal"][0] / float(rk["me_gunluk_mcal"]["min"])),
            float(rk["me_gunluk_mcal"]["hedef_maks"])
            * (bounds["me_mcal"][0] / float(rk["me_gunluk_mcal"]["min"])),
            "Mcal/gün",
            {},
        ),
        (
            "kaba_yem_orani_pct",
            "kaba_yem_orani_pct",
            float(rk["kaba_yem_orani_yuzde_km"]["hedef_min"]),
            float(rk["kaba_yem_orani_yuzde_km"]["hedef_maks"]),
            "% KM",
            {},
        ),
        (
            "ca_pct",
            "ca_pct",
            float(mm["kalsiyum_ca_yuzde_km"]["min"]),
            float(mm["kalsiyum_ca_yuzde_km"]["maks"]),
            "% KM",
            {},
        ),
        (
            "p_pct",
            "p_pct",
            float(mm["fosfor_p_yuzde_km"]["min"]),
            float(mm["fosfor_p_yuzde_km"]["maks"]),
            "% KM",
            {},
        ),
        (
            "ca_p_orani",
            "ca_p_orani",
            float(mm["ca_p_orani"]["min"]),
            float(mm["ca_p_orani"]["maks"]),
            "oran",
            {},
        ),
    ]

    besleme_hedefleri: dict[str, dict[str, Any]] = {}
    for key, stat_key, h_min, h_max, unit, extras in target_specs:
        value = float(ration_stats[stat_key])
        in_target = (h_min - tol) <= value <= (h_max + tol)
        entry: dict[str, Any] = {
            "deger": value,
            "hedef_min": h_min,
            "hedef_maks": h_max,
            "birim": unit,
            "durum": "Optimum" if in_target else "Hedeften Sapma",
        }
        entry.update(extras)
        besleme_hedefleri[key] = entry

    # Tier 3: Clinical risk evaluation (all thresholds read dynamically from constraints)
    nisasta = float(ration_stats["nisasta_pct"])
    nfc = float(ration_stats["nfc_pct"])
    pendf8 = float(ration_stats["pendf_8_mm_pct"])
    pendf1 = float(ration_stats["pendf_1_18_pct"])
    kaba_pct = float(ration_stats["kaba_yem_orani_pct"])

    nisasta_maks = float(rk["nisasta_yuzde_km"]["maks"])
    nisasta_hedef_maks = float(rk["nisasta_yuzde_km"]["hedef_maks"])
    nfc_hedef_maks = float(rk["nfc_yuzde_km"]["hedef_maks"])
    nfc_break = float(rk["nfc_yuzde_km"]["sara_kirilma_esigi"])
    pendf8_min = float(rk["pendf_8_mm_yuzde_km"]["min"])
    pendf8_opt = float(rk["pendf_8_mm_yuzde_km"]["hedef_optimal"])
    pendf8_watch = (pendf8_min + pendf8_opt) / 2.0
    pendf1_min = float(rk["pendf_1_18_yuzde_km"]["min"])
    pendf1_opt = float(rk["pendf_1_18_yuzde_km"]["hedef_optimal"])
    pendf1_watch = (pendf1_min + pendf1_opt) / 2.0
    kaba_min = float(rk["kaba_yem_orani_yuzde_km"]["min"])
    kaba_hedef_min = float(rk["kaba_yem_orani_yuzde_km"]["hedef_min"])

    sara_score = 0
    sara_triggers: list[str] = []

    if nisasta > nisasta_maks + tol:
        sara_score += 2
        sara_triggers.append(f"Yüksek nişasta ({nisasta:.2f}% > %{nisasta_maks:.1f}).")
    elif nisasta > nisasta_hedef_maks + tol:
        sara_score += 1
        sara_triggers.append(
            f"Nişasta üst hedefe yakın/üzerinde ({nisasta:.2f}% > %{nisasta_hedef_maks:.1f})."
        )

    if nfc > nfc_hedef_maks + tol:
        sara_score += 2
        sara_triggers.append(f"Yüksek NFC ({nfc:.2f}% > %{nfc_hedef_maks:.1f}).")
    elif nfc > nfc_break + tol:
        sara_score += 1
        sara_triggers.append(
            f"NFC SARA kırılma eşiği üzerinde ({nfc:.2f}% > %{nfc_break:.1f})."
        )

    if pendf8 < pendf8_min - tol:
        sara_score += 2
        sara_triggers.append(f"Yetersiz peNDF>8 mm ({pendf8:.2f}% < %{pendf8_min:.1f}).")
    elif pendf8 < pendf8_watch - tol:
        sara_score += 1
        sara_triggers.append(f"peNDF>8 mm izleme eşiği altında ({pendf8:.2f}% < %{pendf8_watch:.2f}).")

    if pendf1 < pendf1_min - tol:
        sara_score += 2
        sara_triggers.append(f"Yetersiz peNDF>1.18 mm ({pendf1:.2f}% < %{pendf1_min:.1f}).")
    elif pendf1 < pendf1_watch - tol:
        sara_score += 1
        sara_triggers.append(
            f"peNDF>1.18 mm izleme eşiği altında ({pendf1:.2f}% < %{pendf1_watch:.2f})."
        )

    if kaba_pct < kaba_min - tol:
        sara_score += 2
        sara_triggers.append(f"Yetersiz kaba yem oranı ({kaba_pct:.2f}% < %{kaba_min:.1f}).")
    elif kaba_pct < kaba_hedef_min - tol:
        sara_score += 1
        sara_triggers.append(
            f"Kaba yem oranı alt hedef altında ({kaba_pct:.2f}% < %{kaba_hedef_min:.1f})."
        )

    if sara_score == 0:
        sara_seviye = "Düşük"
    elif sara_score <= 3:
        sara_seviye = "Orta"
    else:
        sara_seviye = "Yüksek"

    ca_pct = float(ration_stats["ca_pct"])
    p_pct = float(ration_stats["p_pct"])
    ca_p = float(ration_stats["ca_p_orani"])
    ca_p_warnings: list[str] = []

    ca_lo, ca_hi = bounds["ca_pct"]
    p_lo, p_hi = bounds["p_pct"]
    cap_lo, cap_hi = bounds["ca_p_orani"]

    if not ((ca_lo - tol) <= ca_pct <= (ca_hi + tol)):
        ca_p_warnings.append(
            f"Ca sınırı dışında ({ca_pct:.3f}%, aralık: {ca_lo:.2f}–{ca_hi:.2f}% KM)."
        )
    if not ((p_lo - tol) <= p_pct <= (p_hi + tol)):
        ca_p_warnings.append(
            f"P sınırı dışında ({p_pct:.3f}%, aralık: {p_lo:.2f}–{p_hi:.2f}% KM)."
        )
    if not ((cap_lo - tol) <= ca_p <= (cap_hi + tol)):
        ca_p_warnings.append(
            f"Ca:P oranı dengesiz ({ca_p:.2f}, aralık: {cap_lo:.1f}–{cap_hi:.1f})."
        )

    return {
        "uygulanan_guvenlik_payi_pct": float(margin_val),
        "sert_kisitlar": sert_kisitlar,
        "tum_sert_kisitlar_gecti": len(kalan_kisitlar) == 0,
        "kalan_kisitlar": kalan_kisitlar,
        "besleme_hedefleri": besleme_hedefleri,
        "klinik_riskler": {
            "sara_riski": {
                "degerlendirme_tipi": "rasyon_temelli_on_tarama_klinik_teshis_degil",
                "seviye": sara_seviye,
                "sara_risk_puani": sara_score,
                "tetikleyiciler": sara_triggers,
                "kullanilan_esikler": {
                    "nisasta_hedef_maks": nisasta_hedef_maks,
                    "nisasta_maks": nisasta_maks,
                    "nfc_sara_kirilma_esigi": nfc_break,
                    "nfc_hedef_maks": nfc_hedef_maks,
                    "pendf_8_mm_min": pendf8_min,
                    "pendf_8_mm_izleme": pendf8_watch,
                    "pendf_1_18_min": pendf1_min,
                    "pendf_1_18_izleme": pendf1_watch,
                    "kaba_yem_min": kaba_min,
                    "kaba_yem_hedef_min": kaba_hedef_min,
                },
            },
            "ca_p_dengesi": {
                "durum": "Dengeli" if not ca_p_warnings else "Uyarı",
                "ca_pct": ca_pct,
                "p_pct": p_pct,
                "ca_p_orani": ca_p,
                "uyarilar": ca_p_warnings,
            },
        },
    }

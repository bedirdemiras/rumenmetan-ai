"""Physics-informed hybrid ML methane predictor and bolus anomaly detection (Step 2.2)."""

from __future__ import annotations

import functools
import math
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

from .methane_engine import AnimalProfile, predict_enteric_methane

ML_FEATURE_COLUMNS: tuple[str, ...] = (
    "dmi_kg",
    "ndf_pct",
    "ee_pct",
    "nisasta_pct",
    "hp_pct",
    "kaba_yem_orani_pct",
    "bw_kg",
    "milk_L",
    "milk_fat_pct",
    "mean_rumen_ph",
)

_REQUIRED_RATION_ML_KEYS: tuple[str, ...] = (
    "dmi_kg",
    "ndf_pct",
    "ee_pct",
    "nisasta_pct",
    "hp_pct",
    "kaba_yem_orani_pct",
)

DATA_SOURCE_NOTE = (
    "Bu model, Niu vd. (2018) Eq. 23 ve rumen pH/nişasta/yağ/kaba yem etkileşimlerinden "
    "türetilen sentetik fizik-bilgili kohort üzerinde eğitilmiş bir surrogate modeldir; "
    "gerçek GreenFeed/SF6/respirasyon odası çiftlik verisiyle yeniden eğitilmeye hazırdır."
)


def _require_finite_float(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} sayısal olmalıdır, verilen: {value!r}")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{name} sonlu bir sayı olmalıdır (NaN/Inf yasak), verilen: {value!r}")
    return fval


def _niu_2018_eq23(
    dmi_kg: np.ndarray | float,
    ndf_pct: np.ndarray | float,
    ee_pct: np.ndarray | float,
    milk_fat_pct: np.ndarray | float,
    bw_kg: np.ndarray | float,
) -> np.ndarray | float:
    """Niu et al. (2018) Eq. 23 EU Animal_C basal methane equation (g CH4/day)."""
    return (
        -52.2
        + 13.0 * dmi_kg
        - 10.9 * ee_pct
        + 2.8 * ndf_pct
        + 7.26 * milk_fat_pct
        + 0.154 * bw_kg
    )


def generate_physics_informed_cohort(
    n_samples: int = 600,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """Generate a deterministic Türkiye dairy cattle cohort anchored on Niu (2018) Eq. 23."""
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 20:
        raise ValueError(f"n_samples en az 20 olan bir tam sayı olmalıdır, verilen: {n_samples!r}")
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError(f"random_state tam sayı (int) olmalıdır, verilen: {random_state!r}")

    rng = np.random.default_rng(random_state)

    bw_kg = rng.uniform(520.0, 780.0, size=n_samples)
    milk_L = rng.uniform(15.0, 50.0, size=n_samples)
    milk_fat_pct = rng.uniform(3.0, 4.6, size=n_samples)

    # Weakly tie DMI to BW and milk yield while strictly clamping to [14, 30] kg/day
    dmi_est = 7.0 + 0.011 * bw_kg + 0.28 * milk_L + rng.normal(0.0, 1.8, size=n_samples)
    dmi_kg = np.clip(dmi_est, 14.0, 30.0)

    kaba_yem_orani_pct = rng.uniform(35.0, 70.0, size=n_samples)
    ndf_pct = np.clip(
        24.0 + 0.24 * kaba_yem_orani_pct + rng.normal(0.0, 2.5, size=n_samples),
        26.0,
        44.0,
    )
    nisasta_pct = np.clip(
        34.0 - 0.24 * kaba_yem_orani_pct + rng.normal(0.0, 2.5, size=n_samples),
        14.0,
        32.0,
    )
    ee_pct = rng.uniform(2.0, 6.5, size=n_samples)
    hp_pct = rng.uniform(13.0, 20.0, size=n_samples)
    mean_rumen_ph = np.clip(
        6.30 - 0.018 * (nisasta_pct - 20.0) + 0.008 * (kaba_yem_orani_pct - 50.0)
        + rng.normal(0.0, 0.14, size=n_samples),
        5.6,
        6.6,
    )

    niu_base = _niu_2018_eq23(dmi_kg, ndf_pct, ee_pct, milk_fat_pct, bw_kg)
    ph_term = 14.0 * (mean_rumen_ph - 6.10) - 18.0 * np.power(
        np.maximum(0.0, 5.95 - mean_rumen_ph), 1.2
    )
    starch_forage_term = -0.55 * (nisasta_pct - 22.0) + 0.22 * (kaba_yem_orani_pct - 50.0)
    lipid_interact = -0.85 * np.maximum(0.0, ee_pct - 4.5) * np.maximum(
        0.0, 6.7 - mean_rumen_ph
    )
    bio_noise = rng.normal(0.0, 12.0, size=n_samples)
    ch4_g_gun = np.maximum(80.0, niu_base + ph_term + starch_forage_term + lipid_interact + bio_noise)

    X = pd.DataFrame(
        {
            "dmi_kg": dmi_kg,
            "ndf_pct": ndf_pct,
            "ee_pct": ee_pct,
            "nisasta_pct": nisasta_pct,
            "hp_pct": hp_pct,
            "kaba_yem_orani_pct": kaba_yem_orani_pct,
            "bw_kg": bw_kg,
            "milk_L": milk_L,
            "milk_fat_pct": milk_fat_pct,
            "mean_rumen_ph": mean_rumen_ph,
        }
    )
    y = pd.Series(ch4_g_gun, name="ch4_g_gun", dtype=float)
    return X, y


class HybridMethaneMLModel:
    """Physics-informed GradientBoosting methane predictor with split-conformal 80% interval."""

    def __init__(self, n_samples: int = 600, random_state: int = 42) -> None:
        self.n_samples = n_samples
        self.random_state = random_state

        X, y = generate_physics_informed_cohort(n_samples=n_samples, random_state=random_state)
        X_dev, X_test, y_dev, y_test = train_test_split(
            X, y, test_size=0.20, random_state=random_state
        )
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            X_dev, y_dev, test_size=0.25, random_state=random_state
        )

        self.feature_bounds: dict[str, tuple[float, float]] = {
            col: (float(X_dev[col].min()), float(X_dev[col].max()))
            for col in ML_FEATURE_COLUMNS
        }

        common_params: dict[str, Any] = {
            "n_estimators": 120,
            "max_depth": 3,
            "learning_rate": 0.06,
            "subsample": 0.85,
            "random_state": random_state,
        }
        self.model_mean = GradientBoostingRegressor(
            loss="squared_error",
            **common_params,
        )
        self.model_lower = GradientBoostingRegressor(
            loss="quantile",
            alpha=0.10,
            **common_params,
        )
        self.model_upper = GradientBoostingRegressor(
            loss="quantile",
            alpha=0.90,
            **common_params,
        )

        self.model_mean.fit(X_fit, y_fit)
        self.model_lower.fit(X_fit, y_fit)
        self.model_upper.fit(X_fit, y_fit)

        # Split-conformal 80% calibration on held-out calibration slice
        y_cal_arr = y_cal.to_numpy(dtype=float)
        q10_cal = self.model_lower.predict(X_cal)
        q90_cal = self.model_upper.predict(X_cal)
        cal_scores = np.maximum(q10_cal - y_cal_arr, y_cal_arr - q90_cal)
        n_cal = len(cal_scores)
        q_level = min(1.0, math.ceil((n_cal + 1) * 0.80) / n_cal)
        self.conformal_q_hat: float = float(np.quantile(cal_scores, q_level, method="higher"))

        # Independent test metrics
        y_test_arr = y_test.to_numpy(dtype=float)
        y_pred = self.model_mean.predict(X_test)
        test_lo = np.minimum(
            np.maximum(0.0, self.model_lower.predict(X_test) - self.conformal_q_hat),
            y_pred,
        )
        test_hi = np.maximum(
            self.model_upper.predict(X_test) + self.conformal_q_hat,
            y_pred,
        )
        coverage = float(np.mean((y_test_arr >= test_lo) & (y_test_arr <= test_hi)))
        rmse = float(np.sqrt(mean_squared_error(y_test_arr, y_pred)))
        y_test_mean = float(np.mean(y_test_arr))
        self.model_metrikleri: dict[str, float | int] = {
            "r2": float(r2_score(y_test_arr, y_pred)),
            "mae_g_day": float(mean_absolute_error(y_test_arr, y_pred)),
            "rmse_g_day": rmse,
            "rmspe_pct": (rmse / y_test_mean) * 100.0 if y_test_mean > 0.0 else 0.0,
            "kapsama_orani_80_pct": coverage,
            "conformal_q_hat_g_day": self.conformal_q_hat,
            "n_egitim": int(len(X_fit)),
            "n_kalibrasyon": int(n_cal),
            "n_test": int(len(X_test)),
        }

        importances = np.asarray(self.model_mean.feature_importances_, dtype=float)
        total_imp = float(np.sum(importances))
        norm_imp = importances / total_imp if total_imp > 0.0 else np.full_like(
            importances, 1.0 / len(ML_FEATURE_COLUMNS)
        )
        pairs = sorted(
            zip(ML_FEATURE_COLUMNS, (float(v) for v in norm_imp)),
            key=lambda kv: kv[1],
            reverse=True,
        )
        self.ozellik_onemleri: dict[str, float] = {k: v for k, v in pairs}

    def predict(
        self,
        ration_stats: Mapping[str, Any],
        animal_profile: AnimalProfile,
        mean_rumen_ph: float = 6.20,
    ) -> dict[str, Any]:
        """Predict enteric CH4 (g/day) with conformal 80% interval, OOD check, and Niu ref."""
        if not isinstance(ration_stats, Mapping):
            raise ValueError("ration_stats sözlük (mapping) olmalıdır.")
        if not isinstance(animal_profile, AnimalProfile):
            raise ValueError("animal_profile bir AnimalProfile örneği olmalıdır.")

        for key in _REQUIRED_RATION_ML_KEYS:
            if key not in ration_stats:
                raise ValueError(f"ration_stats içinde zorunlu '{key}' anahtarı eksik.")

        dmi_kg = _require_finite_float(ration_stats["dmi_kg"], "dmi_kg")
        if dmi_kg <= 0.0:
            raise ValueError(f"dmi_kg pozitif olmalıdır, verilen: {dmi_kg}")

        ndf_pct = _require_finite_float(ration_stats["ndf_pct"], "ndf_pct")
        ee_pct = _require_finite_float(ration_stats["ee_pct"], "ee_pct")
        nisasta_pct = _require_finite_float(ration_stats["nisasta_pct"], "nisasta_pct")
        hp_pct = _require_finite_float(ration_stats["hp_pct"], "hp_pct")
        kaba_pct = _require_finite_float(ration_stats["kaba_yem_orani_pct"], "kaba_yem_orani_pct")
        if ndf_pct < 0.0 or ee_pct < 0.0 or nisasta_pct < 0.0 or hp_pct < 0.0 or kaba_pct < 0.0:
            raise ValueError("Besin oranı yüzdeleri negatif olamaz.")

        ph_val = _require_finite_float(mean_rumen_ph, "mean_rumen_ph")
        if not (3.5 <= ph_val <= 8.5):
            raise ValueError(
                f"mean_rumen_ph fizyolojik [3.5, 8.5] aralığında olmalıdır, verilen: {ph_val}"
            )

        feature_values: dict[str, float] = {
            "dmi_kg": dmi_kg,
            "ndf_pct": ndf_pct,
            "ee_pct": ee_pct,
            "nisasta_pct": nisasta_pct,
            "hp_pct": hp_pct,
            "kaba_yem_orani_pct": kaba_pct,
            "bw_kg": float(animal_profile.bw_kg),
            "milk_L": float(animal_profile.milk_L),
            "milk_fat_pct": float(animal_profile.milk_fat_pct),
            "mean_rumen_ph": ph_val,
        }

        aralik_disi_ozellikler: list[str] = []
        for col in ML_FEATURE_COLUMNS:
            lo_b, hi_b = self.feature_bounds[col]
            if not (lo_b <= feature_values[col] <= hi_b):
                aralik_disi_ozellikler.append(col)
        egitim_araligi_icinde = len(aralik_disi_ozellikler) == 0
        uyarilar: list[str] = []
        if not egitim_araligi_icinde:
            uyarilar.append(
                "Aralık dışı (OOD) ekstrapolasyon uyarısı: şu özellikler eğitim aralığı dışındadır: "
                f"{', '.join(aralik_disi_ozellikler)}. Tahmin güvenilirliği azalabilir."
            )

        feature_row = pd.DataFrame([feature_values], columns=list(ML_FEATURE_COLUMNS))

        ml_val = float(self.model_mean.predict(feature_row)[0])
        raw_lo = float(self.model_lower.predict(feature_row)[0])
        raw_hi = float(self.model_upper.predict(feature_row)[0])
        cal_lo = max(0.0, raw_lo - self.conformal_q_hat)
        cal_hi = raw_hi + self.conformal_q_hat
        alt_g_gun = min(cal_lo, ml_val)
        ust_g_gun = max(cal_hi, ml_val)

        has_ipcc_energy = (
            "gei_mj" in ration_stats
            and "de_ge_est_pct" in ration_stats
            and ration_stats["gei_mj"] is not None
            and ration_stats["de_ge_est_pct"] is not None
        )
        if has_ipcc_energy:
            # Validate energy keys cleanly before calling methane_engine
            _require_finite_float(ration_stats["gei_mj"], "gei_mj")
            _require_finite_float(ration_stats["de_ge_est_pct"], "de_ge_est_pct")
            niu_ref = float(
                predict_enteric_methane(ration_stats, animal_profile)["niu_eu_animal_c"]["ch4_g_day"]
            )
        else:
            niu_ref = float(
                _niu_2018_eq23(
                    dmi_kg,
                    ndf_pct,
                    ee_pct,
                    float(animal_profile.milk_fat_pct),
                    float(animal_profile.bw_kg),
                )
            )

        diff_g = ml_val - niu_ref
        diff_pct = (diff_g / niu_ref) * 100.0 if niu_ref != 0.0 else 0.0

        return {
            "ml_ch4_g_gun": ml_val,
            "tahmin_araligi_80_pct": {
                "alt_g_gun": alt_g_gun,
                "ust_g_gun": ust_g_gun,
            },
            "niu_2018_referans_g_gun": niu_ref,
            "hibrit_fark_g_gun": diff_g,
            "hibrit_fark_pct": diff_pct,
            "ozellik_onemleri": dict(self.ozellik_onemleri),
            "model_metrikleri": dict(self.model_metrikleri),
            "egitim_araligi_icinde": egitim_araligi_icinde,
            "aralik_disi_ozellikler": aralik_disi_ozellikler,
            "uyarilar": uyarilar,
            "gercek_veri_dogrulamasi_yapildi": False,
            "egitim_veri_kaynagi": "sentetik_fizik_tabanli_kohort_niu2018_ipcc",
            "veri_kaynagi_notu": DATA_SOURCE_NOTE,
        }

    def evaluate_on_external_data(
        self,
        df: pd.DataFrame,
        target_col: str = "ch4_g_gun",
    ) -> dict[str, float | int]:
        """Validate model accuracy and conformal 80% coverage on external measured data."""
        if not isinstance(df, pd.DataFrame):
            raise ValueError("df bir pandas DataFrame olmalıdır.")
        if not isinstance(target_col, str) or not target_col.strip():
            raise ValueError("target_col boş olmayan bir metin (str) olmalıdır.")
        if len(df) < 5:
            raise ValueError(
                f"Dış doğrulama için en az 5 satır gereklidir, verilen: {len(df)}."
            )

        required_cols = list(ML_FEATURE_COLUMNS) + [target_col]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"df içinde eksik zorunlu sütunlar: {missing}")

        parsed: dict[str, np.ndarray] = {}
        for col in required_cols:
            vals = np.empty(len(df), dtype=float)
            for idx, raw in enumerate(df[col].tolist()):
                vals[idx] = _require_finite_float(raw, f"df['{col}'][{idx}]")
            parsed[col] = vals

        pct_cols = ("ndf_pct", "ee_pct", "nisasta_pct", "hp_pct", "kaba_yem_orani_pct")
        for idx in range(len(df)):
            if parsed["dmi_kg"][idx] <= 0.0:
                raise ValueError(
                    f"df['dmi_kg'][{idx}] pozitif olmalıdır, verilen: {parsed['dmi_kg'][idx]}"
                )
            ph_v = parsed["mean_rumen_ph"][idx]
            if not (3.5 <= ph_v <= 8.5):
                raise ValueError(
                    f"df['mean_rumen_ph'][{idx}] fizyolojik [3.5, 8.5] aralığında olmalıdır, verilen: {ph_v}"
                )
            for pcol in pct_cols:
                pv = parsed[pcol][idx]
                if not (0.0 <= pv <= 100.0):
                    raise ValueError(
                        f"df['{pcol}'][{idx}] [0.0, 100.0] aralığında olmalıdır, verilen: {pv}"
                    )
            if parsed["bw_kg"][idx] <= 0.0:
                raise ValueError(
                    f"df['bw_kg'][{idx}] pozitif olmalıdır, verilen: {parsed['bw_kg'][idx]}"
                )
            if parsed["milk_L"][idx] < 0.0:
                raise ValueError(
                    f"df['milk_L'][{idx}] negatif olamaz, verilen: {parsed['milk_L'][idx]}"
                )
            if parsed["milk_fat_pct"][idx] < 0.0:
                raise ValueError(
                    f"df['milk_fat_pct'][{idx}] negatif olamaz, verilen: {parsed['milk_fat_pct'][idx]}"
                )
            if parsed[target_col][idx] <= 0.0:
                raise ValueError(
                    f"df['{target_col}'][{idx}] pozitif olmalıdır, verilen: {parsed[target_col][idx]}"
                )

        X_ext = pd.DataFrame({col: parsed[col] for col in ML_FEATURE_COLUMNS}, columns=list(ML_FEATURE_COLUMNS))
        y_ext = parsed[target_col]

        y_pred = self.model_mean.predict(X_ext)
        ext_lo = np.minimum(
            np.maximum(0.0, self.model_lower.predict(X_ext) - self.conformal_q_hat),
            y_pred,
        )
        ext_hi = np.maximum(
            self.model_upper.predict(X_ext) + self.conformal_q_hat,
            y_pred,
        )
        rmse = float(np.sqrt(mean_squared_error(y_ext, y_pred)))
        y_mean = float(np.mean(y_ext))
        r2_val = float(r2_score(y_ext, y_pred)) if len(y_ext) >= 2 else float("nan")

        return {
            "r2": r2_val,
            "mae_g_day": float(mean_absolute_error(y_ext, y_pred)),
            "rmse_g_day": rmse,
            "rmspe_pct": (rmse / y_mean) * 100.0 if y_mean > 0.0 else 0.0,
            "kapsama_orani_80_pct": float(np.mean((y_ext >= ext_lo) & (y_ext <= ext_hi))),
            "n_ornek": int(len(df)),
        }


def _validate_anomaly_series(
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
        raise ValueError(f"{name} yinelenebilir sayısal bir seri olmalıdır.") from exc
    if len(items) == 0:
        raise ValueError(f"{name} boş olamaz.")

    arr = np.empty(len(items), dtype=float)
    for idx, val in enumerate(items):
        fval = _require_finite_float(val, f"{name}[{idx}]")
        if not (min_val <= fval <= max_val):
            raise ValueError(
                f"{name}[{idx}] fizyolojik aralık [{min_val}, {max_val}] dışında: {fval}"
            )
        arr[idx] = fval
    return arr


def detect_bolus_anomalies(
    ph_series: Sequence[float] | np.ndarray,
    temp_series: Sequence[float] | np.ndarray | None = None,
    contamination: float = 0.05,
    random_state: int = 42,
) -> dict[str, Any]:
    """Detect acute bolus telemetry anomalies via IsolationForest + clinical thresholds."""
    ph_arr = _validate_anomaly_series(ph_series, "ph_series", 3.5, 8.5)
    if len(ph_arr) < 6:
        raise ValueError(
            f"Anomali tespiti için en az 6 veri noktası gereklidir, verilen: {len(ph_arr)}"
        )

    contam = _require_finite_float(contamination, "contamination")
    if not (0.0 < contam <= 0.5):
        raise ValueError(f"contamination (0.0, 0.5] aralığında olmalıdır, verilen: {contam}")
    if isinstance(random_state, bool) or not isinstance(random_state, int):
        raise ValueError(f"random_state tam sayı (int) olmalıdır, verilen: {random_state!r}")

    delta_ph = np.diff(ph_arr, prepend=ph_arr[0])
    feature_cols: list[np.ndarray] = [ph_arr, delta_ph]
    clinical_mask = ph_arr < 5.5

    if temp_series is not None:
        temp_arr = _validate_anomaly_series(temp_series, "temp_series", 20.0, 45.0)
        if len(temp_arr) != len(ph_arr):
            raise ValueError(
                f"temp_series uzunluğu ({len(temp_arr)}) ph_series uzunluğu ({len(ph_arr)}) ile "
                "eşleşmiyor."
            )
        delta_temp = np.diff(temp_arr, prepend=temp_arr[0])
        feature_cols.extend([temp_arr, delta_temp])
        clinical_mask = clinical_mask | (temp_arr >= 40.5)

    X = np.column_stack(feature_cols)
    iso = IsolationForest(
        n_estimators=100,
        contamination=contam,
        random_state=random_state,
    )
    iso_labels = iso.fit_predict(X)
    combined_mask = (iso_labels == -1) | clinical_mask
    anomali_indeksleri = [int(i) for i in np.where(combined_mask)[0]]
    toplam_nokta = int(len(ph_arr))
    anomali_sayisi = int(len(anomali_indeksleri))

    return {
        "toplam_nokta": toplam_nokta,
        "anomali_sayisi": anomali_sayisi,
        "anomali_orani_pct": (anomali_sayisi / toplam_nokta) * 100.0,
        "anomali_indeksleri": anomali_indeksleri,
        "yontem": "isolation_forest_ve_klinik_esik",
    }


@functools.lru_cache(maxsize=1)
def get_default_hybrid_model() -> HybridMethaneMLModel:
    """Return a cached, pre-trained default HybridMethaneMLModel instance."""
    return HybridMethaneMLModel(n_samples=600, random_state=42)

"""Phase 1 v1.2.0 data loading and strict schema validation utilities (v1.2.1)."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any, Mapping

import pandas as pd

EXPECTED_VERSION = "1.2.0"
DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data"

EXPECTED_FEED_COLUMNS: tuple[str, ...] = (
    "yem_adi",
    "tur",
    "km_yuzde",
    "hp_yuzde_km",
    "ndf_yuzde_km",
    "adf_yuzde_km",
    "nisasta_yuzde_km",
    "yag_ee_yuzde_km",
    "me_mcal_kg_km",
    "nel_mcal_kg_km",
    "fiyat_tl_kg_yas",
    "ge_mj_kg_km",
    "pef_1_18",
    "pef_8_mm",
    "ca_yuzde_km",
    "p_yuzde_km",
    "kul_yuzde_km",
    "nfc_yuzde_km",
)

NUMERIC_FEED_COLUMNS: tuple[str, ...] = EXPECTED_FEED_COLUMNS[2:]
NON_NEGATIVE_NUTRIENT_COLUMNS: tuple[str, ...] = (
    "hp_yuzde_km",
    "ndf_yuzde_km",
    "adf_yuzde_km",
    "nisasta_yuzde_km",
    "yag_ee_yuzde_km",
    "me_mcal_kg_km",
    "nel_mcal_kg_km",
    "ge_mj_kg_km",
    "ca_yuzde_km",
    "p_yuzde_km",
    "kul_yuzde_km",
    "nfc_yuzde_km",
)
VALID_FEED_TYPES: frozenset[str] = frozenset({"kaba", "enerji", "protein", "mineral"})

PARENT_PROBIOTIC_GROUP_ID = "probiyotikler_ve_canli_maya"

EXPECTED_SELECTABLE_ADDITIVE_IDS: tuple[str, ...] = (
    "asparagopsis_kirmizi_deniz_yosunu",
    "kondanse_tanenler_ct",
    "esansiyel_yag_karisimlari_eo",
    "saccharomyces_cerevisiae_canli_maya",
    "cok_suslu_bakteriyel_probiyotikler_dfm",
)

_REQUIRED_CONSTRAINT_SECTIONS: tuple[str, ...] = (
    "referans_hayvan",
    "rasyon_kisitlari",
    "sara_asidoz_klinik_esikleri",
    "makro_ve_iz_mineral_sinirlari",
    "hammadde_pratik_ust_sinirlari_kg_km_gun",
)

_REQUIRED_REF_REQ_KEYS: tuple[str, ...] = (
    "nel_toplam_mcal_gun_nasem_2021",
    "me_toplam_mcal_gun_nasem_2021",
    "dmi_tahmini_kg_gun_nasem_2021",
)

_MIN_TARGET_MAX_KEYS: tuple[str, ...] = (
    "toplam_ndf_yuzde_km",
    "kaba_yem_ndf_fndf_yuzde_km",
    "adf_yuzde_km",
    "nisasta_yuzde_km",
    "ham_yag_ee_yuzde_km",
    "ham_protein_hp_yuzde_km",
    "nel_gunluk_mcal",
    "me_gunluk_mcal",
    "kaba_yem_orani_yuzde_km",
)

_MIN_OPT_MAX_KEYS: tuple[str, ...] = (
    "pendf_1_18_yuzde_km",
    "pendf_8_mm_yuzde_km",
)


def _validate_version(payload: Mapping[str, Any], source_label: str) -> None:
    meta = payload.get("meta")
    if not isinstance(meta, Mapping):
        raise ValueError(f"{source_label}: 'meta' bloğu eksik veya geçersiz.")
    version = meta.get("versiyon")
    if version != EXPECTED_VERSION:
        raise ValueError(
            f"{source_label}: beklenen versiyon '{EXPECTED_VERSION}', bulunan '{version}'."
        )


def _require_mapping(parent: Mapping[str, Any], key: str, context: str) -> Mapping[str, Any]:
    if key not in parent:
        raise ValueError(f"{context}: zorunlu '{key}' anahtarı eksik.")
    value = parent[key]
    if not isinstance(value, Mapping):
        raise ValueError(f"{context}: '{key}' alanı sözlük (mapping) olmalıdır.")
    return value


def _require_finite_number(parent: Mapping[str, Any], key: str, context: str) -> float:
    if key not in parent:
        raise ValueError(f"{context}: zorunlu '{key}' anahtarı eksik.")
    value = parent[key]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context}: '{key}' sayısal olmalıdır, bulunan: {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise ValueError(f"{context}: '{key}' sonlu bir sayı olmalıdır, bulunan: {value!r}.")
    return fval


VALID_PRICE_SOURCE_STATUSES: frozenset[str] = frozenset(
    {"dogrulanmis_aktif_madde_referansi", "tahmini_senaryo_referansi"}
)


def _validate_additive_entry(
    item: Mapping[str, Any],
    label: str,
    *,
    is_selectable: bool = True,
) -> None:
    if not isinstance(item.get("id"), str) or not item["id"].strip():
        raise ValueError(f"{label}: geçerli bir 'id' alanı bulunamadı.")
    if not isinstance(item.get("tr_ruhsatli"), bool):
        raise ValueError(f"{label}: 'tr_ruhsatli' alanı boolean olmalıdır.")

    cost_block = item.get("maliyet_parametreleri")
    if not isinstance(cost_block, Mapping):
        raise ValueError(f"{label}: 'maliyet_parametreleri' bloğu eksik.")

    for cost_key in ("gunluk_maliyet_usd_bas", "gunluk_maliyet_tl_bas_referans"):
        tier = cost_block.get(cost_key)
        if not isinstance(tier, Mapping):
            raise ValueError(f"{label}: '{cost_key}' bloğu eksik.")
        vals: dict[str, float] = {}
        for bound_key in ("min", "ort", "maks"):
            val = tier.get(bound_key)
            if (
                val is None
                or isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(float(val))
            ):
                raise ValueError(
                    f"{label}: '{cost_key}.{bound_key}' null veya geçersiz sayı ({val!r})."
                )
            vals[bound_key] = float(val)
        if not (0.0 <= vals["min"] <= vals["ort"] <= vals["maks"]):
            raise ValueError(
                f"{label}: '{cost_key}' için 0.0 <= min ({vals['min']}) <= ort ({vals['ort']}) "
                f"<= maks ({vals['maks']}) sıralaması sağlanmıyor."
            )

    if not is_selectable:
        return

    dosage_block = item.get("onerilen_dozaj")
    if not isinstance(dosage_block, Mapping):
        raise ValueError(f"{label}: 'onerilen_dozaj' bloğu eksik veya geçersiz.")
    birim = dosage_block.get("birim")
    if not isinstance(birim, str) or not birim.strip():
        raise ValueError(f"{label}: 'onerilen_dozaj.birim' boş olmayan metin olmalıdır.")
    d_min = _require_finite_number(dosage_block, "min", f"{label}[onerilen_dozaj]")
    d_opt = _require_finite_number(dosage_block, "optimal", f"{label}[onerilen_dozaj]")
    d_maks = _require_finite_number(dosage_block, "maks", f"{label}[onerilen_dozaj]")
    if not (0.0 < d_min <= d_opt <= d_maks):
        raise ValueError(
            f"{label}: 'onerilen_dozaj' için 0.0 < min ({d_min}) <= optimal ({d_opt}) "
            f"<= maks ({d_maks}) sıralaması sağlanmıyor."
        )

    ref_records = cost_block.get("referans_kayitlari")
    if not isinstance(ref_records, Mapping) or len(ref_records) == 0:
        raise ValueError(
            f"{label}: 'maliyet_parametreleri.referans_kayitlari' boş olmayan sözlük olmalıdır."
        )
    if item.get("id") == "kondanse_tanenler_ct" and not isinstance(
        ref_records.get("saf_ozut"), Mapping
    ):
        raise ValueError(
            f"{label}: 'kondanse_tanenler_ct' için 'maliyet_parametreleri.referans_kayitlari.saf_ozut' "
            "kaydı zorunludur."
        )
    for rec_key, rec in ref_records.items():
        rec_ctx = f"{label}[maliyet_parametreleri.referans_kayitlari.{rec_key}]"
        if not isinstance(rec, Mapping):
            raise ValueError(f"{rec_ctx}: kayıt sözlük (mapping) olmalıdır.")
        ref_doz = _require_finite_number(rec, "referans_doz", rec_ctx)
        if ref_doz <= 0.0:
            raise ValueError(f"{rec_ctx}: 'referans_doz' pozitif olmalıdır, bulunan: {ref_doz}.")
        ref_unit = rec.get("referans_doz_birimi")
        if not isinstance(ref_unit, str) or not ref_unit.strip():
            raise ValueError(f"{rec_ctx}: 'referans_doz_birimi' boş olmayan metin olmalıdır.")
        ref_dmi = _require_finite_number(rec, "referans_dmi_kg_gun", rec_ctx)
        if ref_dmi <= 0.0:
            raise ValueError(
                f"{rec_ctx}: 'referans_dmi_kg_gun' pozitif olmalıdır, bulunan: {ref_dmi}."
            )
        cost_tl = _require_finite_number(rec, "gunluk_maliyet_tl", rec_ctx)
        if cost_tl < 0.0:
            raise ValueError(
                f"{rec_ctx}: 'gunluk_maliyet_tl' negatif olamaz, bulunan: {cost_tl}."
            )
        if "aktif_madde_orani" not in rec:
            raise ValueError(f"{rec_ctx}: zorunlu 'aktif_madde_orani' anahtarı eksik.")
        aktif = rec.get("aktif_madde_orani")
        if aktif is not None:
            if (
                isinstance(aktif, bool)
                or not isinstance(aktif, (int, float))
                or not math.isfinite(float(aktif))
                or not (0.0 < float(aktif) <= 1.0)
            ):
                raise ValueError(
                    f"{rec_ctx}: 'aktif_madde_orani' null veya (0.0, 1.0] aralığında sayı "
                    f"olmalıdır, bulunan: {aktif!r}."
                )
        fiyat_tarihi = rec.get("fiyat_tarihi")
        if not isinstance(fiyat_tarihi, str) or not fiyat_tarihi.strip():
            raise ValueError(f"{rec_ctx}: 'fiyat_tarihi' boş olmayan metin olmalıdır.")
        durum = rec.get("fiyat_kaynagi_durumu")
        if not isinstance(durum, str) or durum not in VALID_PRICE_SOURCE_STATUSES:
            raise ValueError(
                f"{rec_ctx}: 'fiyat_kaynagi_durumu' geçersiz ({durum!r}). "
                f"İzin verilenler: {sorted(VALID_PRICE_SOURCE_STATUSES)}."
            )


def load_feeds(
    path: str | Path | None = None,
    *,
    strict_row_count: bool = True,
) -> pd.DataFrame:
    """Load and strictly validate ``data/feeds_tr.csv`` against biological/schema rules."""
    csv_path = Path(path) if path is not None else DEFAULT_DATA_DIR / "feeds_tr.csv"
    df = pd.read_csv(csv_path, encoding="utf-8")

    actual_columns = tuple(df.columns)
    if actual_columns != EXPECTED_FEED_COLUMNS:
        raise ValueError(
            f"feeds_tr.csv sütun uyuşmazlığı.\n"
            f"Beklenen: {EXPECTED_FEED_COLUMNS}\n"
            f"Bulunan : {actual_columns}"
        )

    if strict_row_count and len(df) != 10:
        raise ValueError(f"feeds_tr.csv tam olarak 10 satır içermelidir, bulunan: {len(df)}.")
    if len(df) == 0:
        raise ValueError("feeds_tr.csv boş olamaz.")

    if df["yem_adi"].isna().any() or (df["yem_adi"].astype(str).str.strip() == "").any():
        raise ValueError("feeds_tr.csv: boş 'yem_adi' değeri bulundu.")
    if df["yem_adi"].duplicated().any():
        dupes = df.loc[df["yem_adi"].duplicated(), "yem_adi"].tolist()
        raise ValueError(f"feeds_tr.csv: yinelenen yem adları bulundu: {dupes}")

    validated = df.copy()
    parsed_columns: dict[str, list[float]] = {col: [] for col in NUMERIC_FEED_COLUMNS}

    for pos, (_, row) in enumerate(validated.iterrows(), start=1):
        feed_name = str(row["yem_adi"]).strip()
        row_ctx = f"feeds_tr.csv satır {pos} ('{feed_name}')"

        feed_type = str(row["tur"]).strip()
        if feed_type not in VALID_FEED_TYPES:
            raise ValueError(
                f"{row_ctx} sütun 'tur': geçersiz tür '{feed_type}'. "
                f"İzin verilenler: {sorted(VALID_FEED_TYPES)}."
            )

        vals: dict[str, float] = {}
        for col in NUMERIC_FEED_COLUMNS:
            raw = row[col]
            if isinstance(raw, bool) or pd.isna(raw):
                raise ValueError(
                    f"{row_ctx} sütun '{col}': eksik (NaN) veya geçersiz değer ({raw!r})."
                )
            try:
                fval = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"{row_ctx} sütun '{col}': sayısal olmayan değer ({raw!r})."
                ) from exc
            if not math.isfinite(fval):
                raise ValueError(
                    f"{row_ctx} sütun '{col}': sonlu olmayan değer ({raw!r}; NaN/inf/-inf yasak)."
                )
            vals[col] = fval
            parsed_columns[col].append(fval)

        if not (0.0 < vals["km_yuzde"] <= 100.0):
            raise ValueError(
                f"{row_ctx} sütun 'km_yuzde': (0, 100] aralığında olmalıdır, "
                f"bulunan: {vals['km_yuzde']}."
            )

        for col in NON_NEGATIVE_NUTRIENT_COLUMNS:
            if vals[col] < 0.0:
                raise ValueError(
                    f"{row_ctx} sütun '{col}': besin değeri negatif olamaz, "
                    f"bulunan: {vals[col]}."
                )

        if vals["fiyat_tl_kg_yas"] <= 0.0:
            raise ValueError(
                f"{row_ctx} sütun 'fiyat_tl_kg_yas': fiyat sıfırdan büyük olmalıdır, "
                f"bulunan: {vals['fiyat_tl_kg_yas']}."
            )

        if vals["adf_yuzde_km"] > vals["ndf_yuzde_km"]:
            raise ValueError(
                f"{row_ctx} sütun 'adf_yuzde_km'/'ndf_yuzde_km': "
                f"ADF ({vals['adf_yuzde_km']}) > NDF ({vals['ndf_yuzde_km']}) olamaz."
            )

        pef8 = vals["pef_8_mm"]
        pef1 = vals["pef_1_18"]
        if not (0.0 <= pef8 <= pef1 <= 1.0):
            raise ValueError(
                f"{row_ctx} sütun 'pef_8_mm'/'pef_1_18': "
                f"0.0 <= pef_8_mm ({pef8}) <= pef_1_18 ({pef1}) <= 1.0 koşulu sağlanmıyor."
            )

        if vals["nel_mcal_kg_km"] > vals["me_mcal_kg_km"]:
            raise ValueError(
                f"{row_ctx} sütun 'nel_mcal_kg_km'/'me_mcal_kg_km': "
                f"NEL ({vals['nel_mcal_kg_km']}) > ME ({vals['me_mcal_kg_km']}) olamaz."
            )

        me_mj = vals["me_mcal_kg_km"] * 4.184
        if me_mj > vals["ge_mj_kg_km"] + 0.1:
            raise ValueError(
                f"{row_ctx} sütun 'me_mcal_kg_km'/'ge_mj_kg_km': "
                f"ME*4.184 ({me_mj:.3f} MJ) > GE+0.1 ({vals['ge_mj_kg_km'] + 0.1:.3f} MJ) olamaz."
            )

        if feed_type != "mineral":
            expected_nfc = max(
                0.0,
                100.0
                - vals["ndf_yuzde_km"]
                - vals["hp_yuzde_km"]
                - vals["yag_ee_yuzde_km"]
                - vals["kul_yuzde_km"],
            )
            if abs(vals["nfc_yuzde_km"] - expected_nfc) > 0.5:
                raise ValueError(
                    f"{row_ctx} sütun 'nfc_yuzde_km': NFC ({vals['nfc_yuzde_km']}) "
                    f"beklenen değerle ({expected_nfc:.2f}) 0.5 puandan fazla sapıyor."
                )

    for col in NUMERIC_FEED_COLUMNS:
        validated[col] = pd.Series(parsed_columns[col], index=validated.index, dtype=float)

    return validated


def validate_constraints(data: Mapping[str, Any]) -> dict[str, Any]:
    """Strictly validate required keys, finite numeric types, and min<=max rules."""
    _validate_version(data, "ration_constraints.json")

    for section in _REQUIRED_CONSTRAINT_SECTIONS:
        _require_mapping(data, section, "ration_constraints.json")

    ref_animal = _require_mapping(data, "referans_hayvan", "ration_constraints.json")
    ref_reqs = _require_mapping(
        ref_animal, "hesaplanan_gereksinimler", "ration_constraints.json[referans_hayvan]"
    )
    for key in _REQUIRED_REF_REQ_KEYS:
        val = _require_finite_number(
            ref_reqs, key, "ration_constraints.json[referans_hayvan.hesaplanan_gereksinimler]"
        )
        if val <= 0.0:
            raise ValueError(
                f"ration_constraints.json[referans_hayvan.hesaplanan_gereksinimler]: "
                f"'{key}' pozitif olmalıdır, bulunan: {val}."
            )

    rk = _require_mapping(data, "rasyon_kisitlari", "ration_constraints.json")
    rk_ctx = "ration_constraints.json[rasyon_kisitlari]"

    # dmi_kg_gun: min <= hedef <= maks
    dmi = _require_mapping(rk, "dmi_kg_gun", rk_ctx)
    dmi_min = _require_finite_number(dmi, "min", f"{rk_ctx}.dmi_kg_gun")
    dmi_hedef = _require_finite_number(dmi, "hedef", f"{rk_ctx}.dmi_kg_gun")
    dmi_maks = _require_finite_number(dmi, "maks", f"{rk_ctx}.dmi_kg_gun")
    if not (dmi_min <= dmi_hedef <= dmi_maks):
        raise ValueError(
            f"{rk_ctx}.dmi_kg_gun: min ({dmi_min}) <= hedef ({dmi_hedef}) <= maks ({dmi_maks}) sağlanmıyor."
        )

    for key in _MIN_TARGET_MAX_KEYS:
        block = _require_mapping(rk, key, rk_ctx)
        b_ctx = f"{rk_ctx}.{key}"
        lo = _require_finite_number(block, "min", b_ctx)
        h_lo = _require_finite_number(block, "hedef_min", b_ctx)
        h_hi = _require_finite_number(block, "hedef_maks", b_ctx)
        hi = _require_finite_number(block, "maks", b_ctx)
        if not (lo <= h_lo <= h_hi <= hi):
            raise ValueError(
                f"{b_ctx}: min ({lo}) <= hedef_min ({h_lo}) <= hedef_maks ({h_hi}) <= maks ({hi}) sağlanmıyor."
            )

    # nfc_yuzde_km includes sara_kirilma_esigi
    nfc = _require_mapping(rk, "nfc_yuzde_km", rk_ctx)
    nfc_ctx = f"{rk_ctx}.nfc_yuzde_km"
    nfc_lo = _require_finite_number(nfc, "min", nfc_ctx)
    nfc_h_lo = _require_finite_number(nfc, "hedef_min", nfc_ctx)
    nfc_h_hi = _require_finite_number(nfc, "hedef_maks", nfc_ctx)
    nfc_hi = _require_finite_number(nfc, "maks", nfc_ctx)
    nfc_break = _require_finite_number(nfc, "sara_kirilma_esigi", nfc_ctx)
    if not (nfc_lo <= nfc_h_lo <= nfc_h_hi <= nfc_hi):
        raise ValueError(
            f"{nfc_ctx}: min ({nfc_lo}) <= hedef_min ({nfc_h_lo}) <= hedef_maks ({nfc_h_hi}) <= maks ({nfc_hi}) sağlanmıyor."
        )
    if not (nfc_lo <= nfc_break <= nfc_hi):
        raise ValueError(
            f"{nfc_ctx}: sara_kirilma_esigi ({nfc_break}) [min={nfc_lo}, maks={nfc_hi}] aralığında olmalıdır."
        )

    for key in _MIN_OPT_MAX_KEYS:
        block = _require_mapping(rk, key, rk_ctx)
        b_ctx = f"{rk_ctx}.{key}"
        lo = _require_finite_number(block, "min", b_ctx)
        opt = _require_finite_number(block, "hedef_optimal", b_ctx)
        hi = _require_finite_number(block, "maks", b_ctx)
        if not (lo <= opt <= hi):
            raise ValueError(
                f"{b_ctx}: min ({lo}) <= hedef_optimal ({opt}) <= maks ({hi}) sağlanmıyor."
            )

    mm = _require_mapping(data, "makro_ve_iz_mineral_sinirlari", "ration_constraints.json")
    mm_ctx = "ration_constraints.json[makro_ve_iz_mineral_sinirlari]"

    for key in ("kalsiyum_ca_yuzde_km", "fosfor_p_yuzde_km"):
        block = _require_mapping(mm, key, mm_ctx)
        b_ctx = f"{mm_ctx}.{key}"
        lo = _require_finite_number(block, "min", b_ctx)
        hi = _require_finite_number(block, "maks", b_ctx)
        if not (lo <= hi):
            raise ValueError(f"{b_ctx}: min ({lo}) <= maks ({hi}) sağlanmıyor.")

    ca_p = _require_mapping(mm, "ca_p_orani", mm_ctx)
    cap_ctx = f"{mm_ctx}.ca_p_orani"
    cap_lo = _require_finite_number(ca_p, "min", cap_ctx)
    cap_hedef = _require_finite_number(ca_p, "hedef", cap_ctx)
    cap_hi = _require_finite_number(ca_p, "maks", cap_ctx)
    if not (cap_lo <= cap_hedef <= cap_hi):
        raise ValueError(
            f"{cap_ctx}: min ({cap_lo}) <= hedef ({cap_hedef}) <= maks ({cap_hi}) sağlanmıyor."
        )

    sulfur = _require_mapping(mm, "kukurt_s_yuzde_km", mm_ctx)
    s_ctx = f"{mm_ctx}.kukurt_s_yuzde_km"
    s_hedef = _require_finite_number(sulfur, "hedef", s_ctx)
    s_max = _require_finite_number(sulfur, "maks_toksisite", s_ctx)
    if not (0.0 <= s_hedef <= s_max):
        raise ValueError(
            f"{s_ctx}: 0.0 <= hedef ({s_hedef}) <= maks_toksisite ({s_max}) sağlanmıyor."
        )

    iodine = _require_mapping(mm, "iyot_i_mg_kg_km", mm_ctx)
    i_max = _require_finite_number(iodine, "maks_tolere_edilebilir", f"{mm_ctx}.iyot_i_mg_kg_km")
    if i_max <= 0.0:
        raise ValueError(
            f"{mm_ctx}.iyot_i_mg_kg_km: 'maks_tolere_edilebilir' pozitif olmalıdır, bulunan: {i_max}."
        )

    for rk_key, rk_entry in rk.items():
        if isinstance(rk_entry, Mapping) and "sert_kisit" in rk_entry:
            if not isinstance(rk_entry["sert_kisit"], bool):
                raise ValueError(
                    f"{rk_ctx}.{rk_key}: 'sert_kisit' boolean olmalıdır, "
                    f"bulunan: {rk_entry['sert_kisit']!r}."
                )

    sara = _require_mapping(data, "sara_asidoz_klinik_esikleri", "ration_constraints.json")
    sara_ctx = "ration_constraints.json[sara_asidoz_klinik_esikleri]"
    for sub_key in ("plaizier_2008", "zebeli_2008_2012"):
        sub = _require_mapping(sara, sub_key, sara_ctx)
        sub_ctx = f"{sara_ctx}.{sub_key}"
        ph_val = _require_finite_number(sub, "rumen_ph_esigi", sub_ctx)
        if not (0.0 < ph_val < 14.0):
            raise ValueError(
                f"{sub_ctx}: 'rumen_ph_esigi' (0.0, 14.0) aralığında olmalıdır, bulunan: {ph_val}."
            )
        min_val = _require_finite_number(sub, "gunluk_sure_dakika_esigi", sub_ctx)
        if not (0.0 < min_val <= 1440.0):
            raise ValueError(
                f"{sub_ctx}: 'gunluk_sure_dakika_esigi' (0.0, 1440.0] aralığında olmalıdır, "
                f"bulunan: {min_val}."
            )
    avg_ph = _require_finite_number(sara, "ortalama_gunluk_rumen_ph_min", sara_ctx)
    if not (0.0 < avg_ph < 14.0):
        raise ValueError(
            f"{sara_ctx}: 'ortalama_gunluk_rumen_ph_min' (0.0, 14.0) aralığında olmalıdır, "
            f"bulunan: {avg_ph}."
        )

    caps = _require_mapping(
        data, "hammadde_pratik_ust_sinirlari_kg_km_gun", "ration_constraints.json"
    )
    caps_ctx = "ration_constraints.json[hammadde_pratik_ust_sinirlari_kg_km_gun]"
    if "Kalsiyum Karbonat (Mermer Tozu)" not in caps:
        raise ValueError(
            f"{caps_ctx}: 'Kalsiyum Karbonat (Mermer Tozu)' üst sınırı eksik."
        )
    for feed_name, entry in caps.items():
        if not isinstance(entry, Mapping):
            raise ValueError(f"{caps_ctx}['{feed_name}']: sözlük (mapping) olmalıdır.")
        cap_val = _require_finite_number(entry, "maks_kg_km_gun", f"{caps_ctx}['{feed_name}']")
        if cap_val <= 0.0:
            raise ValueError(
                f"{caps_ctx}['{feed_name}']: 'maks_kg_km_gun' pozitif olmalıdır, bulunan: {cap_val}."
            )

    return dict(data)


def load_additives(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate ``data/additives_meta.json`` (v1.2.0)."""
    json_path = Path(path) if path is not None else DEFAULT_DATA_DIR / "additives_meta.json"
    with json_path.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)

    _validate_version(data, "additives_meta.json")

    rule = data.get("coklu_katki_kurali")
    if not isinstance(rule, Mapping):
        raise ValueError("additives_meta.json: 'coklu_katki_kurali' bloğu eksik.")
    for key in ("maks_es_zamanli_katki", "ayni_ana_grup_cift_secim_yasak", "dogrulama_durumu"):
        if key not in rule:
            raise ValueError(f"additives_meta.json: 'coklu_katki_kurali.{key}' alanı eksik.")

    additives = data.get("katki_maddeleri")
    if not isinstance(additives, list) or len(additives) == 0:
        raise ValueError("additives_meta.json: 'katki_maddeleri' listesi boş veya geçersiz.")

    seen_ids: set[str] = set()
    for parent in additives:
        if not isinstance(parent, Mapping):
            raise ValueError("additives_meta.json: katkı kaydı sözlük olmalıdır.")
        parent_id = parent.get("id")
        parent_label = str(parent_id if isinstance(parent_id, str) and parent_id.strip() else "<bilinmeyen>")
        if not isinstance(parent_id, str) or not parent_id.strip():
            raise ValueError(f"additives_meta.json[{parent_label}]: geçerli bir 'id' alanı bulunamadı.")
        if parent_id in seen_ids:
            raise ValueError(f"additives_meta.json: yinelenen katkı id bulundu: '{parent_id}'.")
        seen_ids.add(parent_id)

        subprofiles = parent.get("alt_profiller")
        _validate_additive_entry(
            parent,
            f"additives_meta.json[{parent_id}]",
            is_selectable=(subprofiles is None),
        )
        if not isinstance(parent.get("ana_grup_kodu"), str) or not parent["ana_grup_kodu"].strip():
            raise ValueError(f"additives_meta.json[{parent_id}]: 'ana_grup_kodu' eksik.")

        if subprofiles is not None:
            if not isinstance(subprofiles, list) or len(subprofiles) == 0:
                raise ValueError(
                    f"additives_meta.json[{parent_id}]: 'alt_profiller' boş veya geçersiz."
                )
            for child in subprofiles:
                if not isinstance(child, Mapping):
                    raise ValueError(
                        f"additives_meta.json[{parent_id}]: alt profil kaydı sözlük olmalıdır."
                    )
                child_id = child.get("id")
                child_label = str(
                    child_id if isinstance(child_id, str) and child_id.strip() else "<bilinmeyen>"
                )
                if not isinstance(child_id, str) or not child_id.strip():
                    raise ValueError(
                        f"additives_meta.json[{parent_id}.{child_label}]: geçerli bir 'id' alanı bulunamadı."
                    )
                if child_id in seen_ids:
                    raise ValueError(
                        f"additives_meta.json: yinelenen katkı id bulundu: '{child_id}'."
                    )
                seen_ids.add(child_id)
                _validate_additive_entry(
                    child,
                    f"additives_meta.json[{parent_id}.{child_id}]",
                    is_selectable=True,
                )

    return data


def load_constraints(path: str | Path | None = None) -> dict[str, Any]:
    """Load and strictly validate ``data/ration_constraints.json`` (v1.2.0)."""
    json_path = Path(path) if path is not None else DEFAULT_DATA_DIR / "ration_constraints.json"
    with json_path.open("r", encoding="utf-8") as handle:
        data: dict[str, Any] = json.load(handle)
    return validate_constraints(data)


def get_selectable_additives(
    additives_data: Mapping[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Return the 5 individually selectable additive profiles.

    Excludes the combined ``probiyotikler_ve_canli_maya`` parent record (4.25% pooled mean)
    and expands its two subprofiles while injecting ``ana_grup_kodu`` and ``ana_grup_id``.
    """
    payload = additives_data if additives_data is not None else load_additives()
    selectable: dict[str, dict[str, Any]] = {}

    for parent in payload["katki_maddeleri"]:
        subprofiles = parent.get("alt_profiller")
        if subprofiles:
            parent_group_code = parent["ana_grup_kodu"]
            parent_id = parent["id"]
            for child in subprofiles:
                child_copy = copy.deepcopy(dict(child))
                child_copy["ana_grup_kodu"] = parent_group_code
                child_copy["ana_grup_id"] = parent_id
                selectable[child_copy["id"]] = child_copy
        else:
            item_copy = copy.deepcopy(dict(parent))
            selectable[item_copy["id"]] = item_copy

    if PARENT_PROBIOTIC_GROUP_ID in selectable:
        raise ValueError(
            f"Üst grup '{PARENT_PROBIOTIC_GROUP_ID}' seçilebilir profiller arasında yer almamalıdır."
        )
    if set(selectable.keys()) != set(EXPECTED_SELECTABLE_ADDITIVE_IDS):
        raise ValueError(
            f"Beklenen 5 seçilebilir katkı profili bulunamadı.\n"
            f"Beklenen: {EXPECTED_SELECTABLE_ADDITIVE_IDS}\n"
            f"Bulunan : {tuple(selectable.keys())}"
        )

    return {additive_id: selectable[additive_id] for additive_id in EXPECTED_SELECTABLE_ADDITIVE_IDS}

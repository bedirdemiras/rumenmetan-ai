"""CSV and veterinary PDF prescription export utilities (Phase 2 Step 2.3)."""

from __future__ import annotations

import csv
import io
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .data_loader import load_feeds
from .methane_engine import AnimalProfile

UNAVAILABLE_LABEL = "Hesaplanamaz (veri/maliyet eksik)"

_TURKISH_TO_ASCII = str.maketrans(
    {
        "ç": "c",
        "Ç": "C",
        "ğ": "g",
        "Ğ": "G",
        "ı": "i",
        "İ": "I",
        "ö": "o",
        "Ö": "O",
        "ş": "s",
        "Ş": "S",
        "ü": "u",
        "Ü": "U",
        "₄": "4",
        "₂": "2",
        "₃": "3",
        "⁻": "-",
        "⁺": "+",
        "–": "-",
        "—": "-",
        "→": "->",
        "≥": ">=",
        "≤": "<=",
        "≈": "~",
        "±": "+/-",
        "²": "2",
        "°": " deg",
    }
)

_DEJAVU_REGULAR_CANDIDATES: tuple[Path, ...] = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
    Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
    Path("/Library/Fonts/DejaVuSans.ttf"),
    Path("C:/Windows/Fonts/DejaVuSans.ttf"),
)
_DEJAVU_BOLD_CANDIDATES: tuple[Path, ...] = (
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    Path("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf"),
    Path("/Library/Fonts/DejaVuSans-Bold.ttf"),
    Path("C:/Windows/Fonts/DejaVuSans-Bold.ttf"),
)


def _fmt_num(val: Any, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return UNAVAILABLE_LABEL
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return str(val)
    return f"{fval:.{decimals}f}{suffix}"


def _require_feasible_opt(opt_result: Mapping[str, Any]) -> None:
    if not isinstance(opt_result, Mapping):
        raise ValueError("opt_result bir sözlük (mapping) olmalıdır.")
    if not bool(opt_result.get("feasible")) or opt_result.get("ration_stats") is None:
        raise ValueError(
            "Çözümsüz (feasible=False) optimizasyon sonucu dışa aktarılamaz. "
            "Lütfen önce uygun bir rasyon çözümü üretiniz."
        )


def _build_tmr_rows(
    opt_result: Mapping[str, Any],
    feeds_df: pd.DataFrame,
) -> tuple[list[dict[str, Any]], float, float, float]:
    ration_km = opt_result.get("ration_km", {})
    if not isinstance(ration_km, Mapping):
        raise ValueError("opt_result['ration_km'] sözlük olmalıdır.")

    feed_lookup = feeds_df.set_index("yem_adi")
    rows: list[dict[str, Any]] = []
    total_km = 0.0
    total_yas = 0.0
    total_cost = 0.0

    for feed_name, raw_km in ration_km.items():
        km_kg = float(raw_km)
        if km_kg <= 1e-9:
            continue
        if feed_name not in feed_lookup.index:
            raise ValueError(f"Rasyondaki yem '{feed_name}' feeds_df içinde bulunamadı.")
        info = feed_lookup.loc[feed_name]
        km_pct = float(info["km_yuzde"])
        price_yas = float(info["fiyat_tl_kg_yas"])
        yas_kg = km_kg / (km_pct / 100.0)
        cost_tl = yas_kg * price_yas
        rows.append(
            {
                "yem_adi": str(feed_name),
                "tur": str(info["tur"]),
                "km_yuzde": km_pct,
                "km_kg": km_kg,
                "yas_kg": yas_kg,
                "price_yas": price_yas,
                "cost_tl": cost_tl,
            }
        )
        total_km += km_kg
        total_yas += yas_kg
        total_cost += cost_tl

    for row in rows:
        row["km_pay_pct"] = (row["km_kg"] / total_km * 100.0) if total_km > 0.0 else 0.0

    rows.sort(key=lambda r: r["km_kg"], reverse=True)
    return rows, total_km, total_yas, total_cost


def build_ration_csv_bytes(
    opt_result: Mapping[str, Any],
    feeds_df: pd.DataFrame | None = None,
    additive_result: Mapping[str, Any] | None = None,
    herd_result: Mapping[str, Any] | None = None,
) -> bytes:
    """Build an Excel-compatible UTF-8-SIG CSV export of ration, methane, and additive outputs."""
    _require_feasible_opt(opt_result)
    feeds = feeds_df if feeds_df is not None else load_feeds()
    stats = opt_result["ration_stats"]
    methane = opt_result.get("methane") or {}
    rows, total_km, total_yas, total_cost = _build_tmr_rows(opt_result, feeds)

    buf = io.StringIO()
    writer = csv.writer(buf, delimiter=";")

    writer.writerow(["RumenMetan AI — Rasyon Optimizasyon Raporu"])
    writer.writerow(["Olusturma Zamani", datetime.now().strftime("%Y-%m-%d %H:%M")])
    writer.writerow(["Alpha (0=Maliyet, 1=Metan)", f"{float(opt_result.get('alpha', 0.0)):.2f}"])
    writer.writerow(
        ["Güvenlik Payı (%)", f"{float(opt_result.get('safety_margin_pct', 0.0)):.2f}"]
    )
    writer.writerow([])

    writer.writerow(["[1] TMR HAMMADDE BİLEŞİMİ"])
    writer.writerow(
        [
            "Hammadde",
            "Tür",
            "KM (%)",
            "KM Miktar (kg/gün)",
            "Yaş Miktar (kg/gün)",
            "KM Payı (%)",
            "Birim Fiyat Yaş (TL/kg)",
            "Günlük Maliyet (TL/gün)",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r["yem_adi"],
                r["tur"],
                f"{r['km_yuzde']:.2f}",
                f"{r['km_kg']:.3f}",
                f"{r['yas_kg']:.3f}",
                f"{r['km_pay_pct']:.2f}",
                f"{r['price_yas']:.2f}",
                f"{r['cost_tl']:.2f}",
            ]
        )
    writer.writerow(
        [
            "TOPLAM",
            "-",
            "-",
            f"{total_km:.3f}",
            f"{total_yas:.3f}",
            "100.00",
            "-",
            f"{total_cost:.2f}",
        ]
    )
    writer.writerow([])

    writer.writerow(["[2] BESİN DEĞERLERİ ÖZETİ"])
    writer.writerow(["Gösterge", "Değer"])
    for label, key, dec, suf in (
        ("Günlük Yem Maliyeti (TL/baş)", "maliyet_tl_gun", 2, ""),
        ("Süt Başına Maliyet (TL/L)", "maliyet_tl_L_sut", 2, ""),
        ("Kuru Madde Tüketimi — DMI (kg/gün)", "dmi_kg", 2, ""),
        ("Toplam Yaş Yem (kg/gün)", "yas_kg", 2, ""),
        ("Ham Protein — HP (% KM)", "hp_pct", 2, ""),
        ("Toplam NDF (% KM)", "ndf_pct", 2, ""),
        ("Kaba Yem NDF — fNDF (% KM)", "fndf_pct", 2, ""),
        ("ADF (% KM)", "adf_pct", 2, ""),
        ("peNDF > 1.18 mm (% KM)", "pendf_1_18_pct", 2, ""),
        ("peNDF > 8 mm (% KM)", "pendf_8_mm_pct", 2, ""),
        ("Nişasta (% KM)", "nisasta_pct", 2, ""),
        ("NFC (% KM)", "nfc_pct", 2, ""),
        ("Ham Yağ — EE (% KM)", "ee_pct", 2, ""),
        ("NEL (Mcal/gün)", "nel_mcal", 2, ""),
        ("ME (Mcal/gün)", "me_mcal", 2, ""),
        ("Kaba Yem Oranı (% KM)", "kaba_yem_orani_pct", 2, ""),
        ("Kalsiyum — Ca (% KM)", "ca_pct", 3, ""),
        ("Fosfor — P (% KM)", "p_pct", 3, ""),
        ("Ca:P Oranı", "ca_p_orani", 2, ""),
    ):
        writer.writerow([label, _fmt_num(stats.get(key), dec, suf)])
    writer.writerow([])

    writer.writerow(["[3] BAZAL ENTERİK METAN TAHMİNLERİ"])
    writer.writerow(["Model", "CH4 (g/baş/gün)"])
    if "niu_eu_animal_c" in methane:
        writer.writerow(
            ["Niu vd. (2018) Eq. 23", _fmt_num(methane["niu_eu_animal_c"].get("ch4_g_day"), 2)]
        )
    if "ipcc_2019_tier2" in methane:
        writer.writerow(
            [
                f"IPCC (2019) Tier 2 (Ym=%{methane['ipcc_2019_tier2'].get('ym_pct', '')})",
                _fmt_num(methane["ipcc_2019_tier2"].get("ch4_g_day"), 2),
            ]
        )
    if "nasem_2021_eq14_1a" in methane:
        writer.writerow(
            ["NASEM (2021) Eq. 14-1a", _fmt_num(methane["nasem_2021_eq14_1a"].get("ch4_g_day"), 2)]
        )

    if additive_result is not None:
        writer.writerow([])
        writer.writerow(["[4] DOĞAL KATKI MADDELERİ ÖZETİ"])
        writer.writerow(["Gösterge", "Değer"])
        writer.writerow(["Mod", str(additive_result.get("mode", "-"))])
        writer.writerow(["Net CH4 Azaltımı (%)", _fmt_num(additive_result.get("net_ch4_azalma_pct"), 2)])
        writer.writerow(["Bazal CH4 (g/gün)", _fmt_num(additive_result.get("base_ch4_g_day"), 2)])
        writer.writerow(["Katkılı CH4 (g/gün)", _fmt_num(additive_result.get("yeni_ch4_g_day"), 2)])
        writer.writerow(
            [
                "Toplam Katkı Maliyeti (TL/baş/gün)",
                _fmt_num(additive_result.get("toplam_katki_maliyeti_tl_gun"), 2),
            ]
        )
        for det in additive_result.get("katki_detaylari", []):
            writer.writerow(
                [
                    f"Katkı: {det.get('ad_tr', det.get('id'))}",
                    f"Doz={det.get('uygulanan_doz')} ({det.get('doz_bazi')}), "
                    f"CH4={_fmt_num(det.get('ch4_azalma_pct'), 2)}%, "
                    f"Maliyet={_fmt_num(det.get('gunluk_maliyet_tl'), 2)} TL",
                ]
            )

    if herd_result is not None:
        writer.writerow([])
        writer.writerow(["[5] SÜRÜ EKONOMİSİ VE KARBON ETKİSİ"])
        writer.writerow(["Gösterge", "Değer"])
        writer.writerow(["Sürü Büyüklüğü (baş)", str(herd_result.get("herd_size", "-"))])
        writer.writerow(
            [
                "Yıllık Sürü CO2e Azaltımı (ton CO2e/yıl)",
                _fmt_num(herd_result.get("yillik_azaltilan_ton_co2e"), 2),
            ]
        )
        writer.writerow(
            [
                "Günlük Ek Maliyet (TL/sürü/gün)",
                _fmt_num(herd_result.get("gunluk_ek_maliyet_suru_tl"), 2),
            ]
        )
        writer.writerow(
            [
                "Günlük Net Ekonomik Maliyet (TL/sürü/gün)",
                _fmt_num(herd_result.get("gunluk_net_ekonomik_maliyet_suru_tl"), 2),
            ]
        )
        writer.writerow(
            [
                "Net Karbon Başabaş Fiyatı (TL/ton CO2e)",
                _fmt_num(herd_result.get("net_basabas_karbon_fiyati_tl_ton_co2e"), 2),
            ]
        )

    return buf.getvalue().encode("utf-8-sig")


def _register_pdf_fonts() -> tuple[str, str, bool]:
    """Register DejaVuSans fonts if present on host; otherwise fall back to Helvetica + ASCII."""
    regular_path = next((p for p in _DEJAVU_REGULAR_CANDIDATES if p.is_file()), None)
    bold_path = next((p for p in _DEJAVU_BOLD_CANDIDATES if p.is_file()), None)
    if regular_path is not None:
        try:
            if "DejaVuSans" not in pdfmetrics.getRegisteredFontNames():
                pdfmetrics.registerFont(TTFont("DejaVuSans", str(regular_path)))
            if bold_path is not None:
                if "DejaVuSans-Bold" not in pdfmetrics.getRegisteredFontNames():
                    pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", str(bold_path)))
                return "DejaVuSans", "DejaVuSans-Bold", True
            return "DejaVuSans", "DejaVuSans", True
        except Exception:
            pass
    return "Helvetica", "Helvetica-Bold", False


def build_prescription_pdf_bytes(
    animal_profile: AnimalProfile,
    opt_result: Mapping[str, Any],
    feeds_df: pd.DataFrame | None = None,
    additive_result: Mapping[str, Any] | None = None,
    herd_result: Mapping[str, Any] | None = None,
    microbiome_result: Mapping[str, Any] | None = None,
    ml_result: Mapping[str, Any] | None = None,
    mode: str = "tr_saha",
) -> bytes:
    """Generate a 1–2 page veterinary ration and methane optimization prescription PDF."""
    _require_feasible_opt(opt_result)
    feeds = feeds_df if feeds_df is not None else load_feeds()
    stats = opt_result["ration_stats"]
    methane = opt_result.get("methane") or {}
    scorecard = opt_result.get("scorecard") or {}
    tmr_rows, total_km, total_yas, total_cost = _build_tmr_rows(opt_result, feeds)

    font_reg, font_bold, has_unicode = _register_pdf_fonts()

    def tx(text: Any) -> str:
        s = str(text)
        if not has_unicode:
            s = s.translate(_TURKISH_TO_ASCII)
        return escape(s)

    def raw_tx(text: Any) -> str:
        s = str(text)
        return s if has_unicode else s.translate(_TURKISH_TO_ASCII)

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=14 * mm,
        rightMargin=14 * mm,
        topMargin=14 * mm,
        bottomMargin=14 * mm,
        title="Veteriner Rasyon ve Metan Optimizasyon Recetesi",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "RxTitle",
        parent=styles["Heading1"],
        fontName=font_bold,
        fontSize=14,
        leading=18,
        textColor=colors.HexColor("#1B4332"),
        spaceAfter=2 * mm,
    )
    subtitle_style = ParagraphStyle(
        "RxSub",
        parent=styles["Normal"],
        fontName=font_reg,
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#4A5568"),
        spaceAfter=3 * mm,
    )
    sec_style = ParagraphStyle(
        "RxSec",
        parent=styles["Heading2"],
        fontName=font_bold,
        fontSize=10.5,
        leading=13,
        textColor=colors.HexColor("#1B4332"),
        spaceBefore=3.5 * mm,
        spaceAfter=1.5 * mm,
    )
    body_style = ParagraphStyle(
        "RxBody",
        parent=styles["Normal"],
        fontName=font_reg,
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#1F2937"),
    )
    warn_style = ParagraphStyle(
        "RxWarn",
        parent=styles["Normal"],
        fontName=font_bold,
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#991B1B"),
        backColor=colors.HexColor("#FEE2E2"),
        borderPadding=4,
        spaceAfter=2 * mm,
    )
    footer_style = ParagraphStyle(
        "RxFooter",
        parent=styles["Normal"],
        fontName=font_reg,
        fontSize=7.2,
        leading=9.5,
        textColor=colors.HexColor("#6B7280"),
        spaceBefore=4 * mm,
    )

    def make_table(
        data: list[list[str]],
        col_widths: list[float],
        header_bg: str = "#1B4332",
        total_last_row: bool = False,
    ) -> Table:
        safe_data = [[raw_tx(c) for c in row] for row in data]
        tbl = Table(safe_data, colWidths=col_widths, repeatRows=1)
        cmds: list[Any] = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), font_bold),
            ("FONTNAME", (0, 1), (-1, -1), font_reg),
            ("FONTSIZE", (0, 0), (-1, -1), 7.8),
            ("LEADING", (0, 0), (-1, -1), 10),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
            ("TOPPADDING", (0, 0), (-1, -1), 3.2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
            ("LEFTPADDING", (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]
        if total_last_row and len(safe_data) >= 2:
            cmds.append(("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#ECFDF5")))
            cmds.append(("FONTNAME", (0, -1), (-1, -1), font_bold))
        tbl.setStyle(TableStyle(cmds))
        return tbl

    story: list[Any] = []
    mode_label = (
        "TR Ruhsatlı Saha Modu" if mode == "tr_saha" else "Ar-Ge Simülasyon Modu"
    )
    story.append(Paragraph(tx("Veteriner Rasyon & Metan Optimizasyon Reçetesi"), title_style))
    story.append(
        Paragraph(
            tx(
                f"RumenMetan AI | Çalışma Modu: {mode_label} | Tarih: "
                f"{datetime.now().strftime('%d.%m.%Y %H:%M')} | "
                f"Alpha: {float(opt_result.get('alpha', 0.0)):.2f} | "
                f"Güvenlik Payı: %{float(opt_result.get('safety_margin_pct', 0.0)):.1f}"
            ),
            subtitle_style,
        )
    )

    if mode != "tr_saha":
        story.append(
            Paragraph(
                tx(
                    "UYARI: Bu belge Ar-Ge Simülasyon Modunda oluşturulmuştur. "
                    "Türkiye'de ruhsatsız veya deneysel yüksek dozlu katkılar otomatik saha önerisine "
                    "giremez; yalnızca akademik/simülasyon amaçlıdır."
                ),
                warn_style,
            )
        )

    # 1. Hayvan Profili
    story.append(Paragraph(tx("1. Hayvan Profili ve Temel KPI"), sec_style))
    prof_rows = [
        ["Canlı Ağırlık (kg)", "Süt Verimi (L/gün)", "Yağ / Protein (%)", "DIM / Parity", "Maliyet (TL/baş | TL/L)"],
        [
            f"{animal_profile.bw_kg:.0f}",
            f"{animal_profile.milk_L:.1f}",
            f"{animal_profile.milk_fat_pct:.2f} / {animal_profile.milk_protein_pct:.2f}",
            f"{animal_profile.dim} / {animal_profile.parity}",
            f"{_fmt_num(stats.get('maliyet_tl_gun'), 2)} | {_fmt_num(stats.get('maliyet_tl_L_sut'), 2)}",
        ],
    ]
    story.append(make_table(prof_rows, [31 * mm, 32 * mm, 34 * mm, 29 * mm, 56 * mm]))

    # 2. TMR Tablosu
    story.append(Paragraph(tx("2. Optimize TMR Hammadde Bileşimi"), sec_style))
    tmr_data = [["Hammadde", "Tür", "KM %", "KM (kg)", "Yaş (kg)", "Pay %", "Maliyet (TL)"]]
    for r in tmr_rows:
        tmr_data.append(
            [
                r["yem_adi"],
                r["tur"],
                f"{r['km_yuzde']:.1f}",
                f"{r['km_kg']:.3f}",
                f"{r['yas_kg']:.3f}",
                f"{r['km_pay_pct']:.1f}",
                f"{r['cost_tl']:.2f}",
            ]
        )
    tmr_data.append(
        ["TOPLAM", "-", "-", f"{total_km:.3f}", f"{total_yas:.3f}", "100.0", f"{total_cost:.2f}"]
    )
    story.append(
        make_table(
            tmr_data,
            [58 * mm, 20 * mm, 16 * mm, 21 * mm, 22 * mm, 18 * mm, 27 * mm],
            total_last_row=True,
        )
    )

    # 3. 3 Kademeli Skor Kartı
    story.append(Paragraph(tx("3. 3 Kademeli Veteriner Skor Kartı"), sec_style))
    sara_info = (scorecard.get("klinik_riskler") or {}).get("sara_riski") or {}
    cap_info = (scorecard.get("klinik_riskler") or {}).get("ca_p_dengesi") or {}
    sc_rows = [
        ["Kademe", "Durum / Sonuç"],
        [
            "1. Sert Kısıtlar",
            f"{'TÜMÜ GEÇTİ' if scorecard.get('tum_sert_kisitlar_gecti') else 'İHLAL VAR'} "
            f"(Uygulanan Güvenlik Payı: %{float(scorecard.get('uygulanan_guvenlik_payi_pct', 0.0)):.1f})",
        ],
        [
            "2. Ana Besin Özeti",
            f"HP: {_fmt_num(stats.get('hp_pct'), 2)}% | NDF: {_fmt_num(stats.get('ndf_pct'), 2)}% | "
            f"Nişasta: {_fmt_num(stats.get('nisasta_pct'), 2)}% | peNDF>1.18: {_fmt_num(stats.get('pendf_1_18_pct'), 2)}% | "
            f"NEL: {_fmt_num(stats.get('nel_mcal'), 2)} Mcal",
        ],
        [
            "3. Klinik Riskler (Ön Tarama)",
            f"SARA: {sara_info.get('seviye', '-')} (Puan: {sara_info.get('sara_risk_puani', '-')}) | "
            f"Ca/P: {cap_info.get('durum', '-')} ({_fmt_num(cap_info.get('ca_p_orani'), 2)})",
        ],
    ]
    story.append(make_table(sc_rows, [48 * mm, 134 * mm], header_bg="#2D6A4F"))

    # 4. Enterik Metan Karşılaştırması
    story.append(Paragraph(tx("4. Enterik Metan Tahmin Karşılaştırması"), sec_style))
    met_data = [["Model", "CH4 (g/baş/gün)", "Açıklama / Aralık"]]
    if "niu_eu_animal_c" in methane:
        n = methane["niu_eu_animal_c"]
        met_data.append(
            [
                "Niu vd. (2018) Eq. 23",
                _fmt_num(n.get("ch4_g_day"), 1),
                f"RMSPE bandı: {_fmt_num(n.get('alt_sinir_g_day'), 1)} - {_fmt_num(n.get('ust_sinir_g_day'), 1)} g",
            ]
        )
    if "ipcc_2019_tier2" in methane:
        ip = methane["ipcc_2019_tier2"]
        met_data.append(
            [
                "IPCC (2019) Tier 2",
                _fmt_num(ip.get("ch4_g_day"), 1),
                f"Ym = %{_fmt_num(ip.get('ym_pct'), 1)}",
            ]
        )
    if "nasem_2021_eq14_1a" in methane:
        ns = methane["nasem_2021_eq14_1a"]
        met_data.append(
            ["NASEM (2021) Eq. 14-1a", _fmt_num(ns.get("ch4_g_day"), 1), "FA=EE-1.0 tahmini"]
        )
    if ml_result is not None:
        iv = ml_result.get("tahmin_araligi_80_pct") or {}
        ood_txt = "Eğitim aralığı içinde" if ml_result.get("egitim_araligi_icinde") else "OOD uyarısı"
        met_data.append(
            [
                "Hibrit ML (Conformal)",
                _fmt_num(ml_result.get("ml_ch4_g_gun"), 1),
                f"%80 aralık: {_fmt_num(iv.get('alt_g_gun'), 1)} - {_fmt_num(iv.get('ust_g_gun'), 1)} g ({ood_txt})",
            ]
        )
    story.append(make_table(met_data, [48 * mm, 32 * mm, 102 * mm]))

    # 5. Doğal Katkılar & Sürü Ekonomisi
    if additive_result is not None:
        story.append(Paragraph(tx("5. Doğal Katkı Maddeleri ve Doz Güvenliği"), sec_style))
        det_rows = [["Katkı", "Doz", "CH4 Etkisi (%)", "Maliyet (TL/gün)"]]
        for det in additive_result.get("katki_detaylari", []):
            det_rows.append(
                [
                    str(det.get("ad_tr", det.get("id"))),
                    f"{det.get('uygulanan_doz')} ({det.get('doz_bazi', '-')})",
                    _fmt_num(det.get("ch4_azalma_pct"), 2),
                    _fmt_num(det.get("gunluk_maliyet_tl"), 2),
                ]
            )
        if len(det_rows) == 1:
            det_rows.append(["Katkı seçilmedi", "-", "0.00", "0.00"])
        else:
            det_rows.append(
                [
                    "NET KOMBİNE ETKİ",
                    str(additive_result.get("dogrulama_durumu", "-")),
                    _fmt_num(additive_result.get("net_ch4_azalma_pct"), 2),
                    _fmt_num(additive_result.get("toplam_katki_maliyeti_tl_gun"), 2),
                ]
            )
        story.append(
            make_table(
                det_rows,
                [60 * mm, 52 * mm, 32 * mm, 38 * mm],
                total_last_row=(len(det_rows) > 2),
            )
        )
        for kw in additive_result.get("kirmizi_uyarilar", []):
            story.append(Spacer(1, 1.5 * mm))
            story.append(Paragraph(tx(kw), warn_style))
        for uw in additive_result.get("uyarilar", [])[:4]:
            story.append(Paragraph(tx(f"• {uw}"), body_style))

    if herd_result is not None:
        story.append(Paragraph(tx("6. Sürü Ekonomisi ve Karbon Etkisi"), sec_style))
        h_rows = [
            ["Gösterge", "Değer"],
            ["Sürü Büyüklüğü", f"{herd_result.get('herd_size', '-')} baş"],
            [
                "Yıllık Sürü CO2e Azaltımı",
                _fmt_num(herd_result.get("yillik_azaltilan_ton_co2e"), 2, " ton CO2e/yıl"),
            ],
            [
                "Günlük Katkı/Ek Yem Maliyeti",
                _fmt_num(herd_result.get("gunluk_ek_maliyet_suru_tl"), 2, " TL/sürü/gün"),
            ],
            [
                "Net Günlük Sürü Etkisi (DMI + Süt + Katkı)",
                _fmt_num(herd_result.get("gunluk_net_ekonomik_maliyet_suru_tl"), 2, " TL/sürü/gün"),
            ],
            [
                "Net Başabaş Karbon Fiyatı",
                _fmt_num(herd_result.get("net_basabas_karbon_fiyati_tl_ton_co2e"), 2, " TL/ton CO2e"),
            ],
        ]
        story.append(make_table(h_rows, [82 * mm, 100 * mm], header_bg="#2D6A4F"))

    # 7. Mikrobiyom Proxy Özeti
    if microbiome_result is not None:
        story.append(Paragraph(tx("7. Rumen Mikrobiyom Modülasyonu (Mekanistik Proxy)"), sec_style))
        m_rows = [["Fonksiyonel Grup", "Skor (0-100)", "Yön"]]
        for g_key, g_val in (microbiome_result.get("fonksiyonel_gruplar") or {}).items():
            m_rows.append(
                [
                    g_key.replace("_", " "),
                    _fmt_num(g_val.get("skor"), 1),
                    str(g_val.get("yon", "-")),
                ]
            )
        story.append(make_table(m_rows, [94 * mm, 36 * mm, 52 * mm], header_bg="#40916C"))
        story.append(
            Paragraph(
                tx(
                    f"A:P Oranı (proxy): {_fmt_num(microbiome_result.get('tahmini_asetat_propiyonat_orani'), 2)} | "
                    f"H2 Yutak: {microbiome_result.get('h2_yutak_dengesi', '-')} | "
                    f"Bileşik Sağlık Skoru: {_fmt_num(microbiome_result.get('mikrobiyom_saglik_skoru_0_100'), 1)}/100"
                ),
                body_style,
            )
        )

    story.append(
        Paragraph(
            tx(
                "BİLİMSEL VE KLİNİK SORUMLULUK NOTU: Bu reçete zooteknistler ve veteriner hekimler "
                "için karar destek çıktısıdır; saha uygulaması öncesinde yem analizi, hayvan muayenesi "
                "ve yerel mevzuat/ürün ruhsat kontrolü yapılmalıdır. Mikrobiyom göstergeleri 16S rRNA "
                "veya metagenomik ölçüm değil mekanistik literatür proxy'sidir. ML modeli sentetik "
                "fizik-bilgili kohort üzerinde eğitilmiştir (gercek_veri_dogrulamasi_yapildi=False)."
            ),
            footer_style,
        )
    )

    doc.build(story)
    return buf.getvalue()

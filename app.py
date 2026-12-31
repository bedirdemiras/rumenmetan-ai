"""RumenMetan AI v2.5 — Ferah, 2 Sütunlu Koyu Biotech SaaS Karar Destek Arayüzü."""

from __future__ import annotations

import html
import io
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from src import (
    AnimalProfile,
    build_prescription_pdf_bytes,
    build_ration_csv_bytes,
    detect_bolus_anomalies,
    evaluate_additive_herd_scenario,
    evaluate_bolus_sara_risk,
    evaluate_microbiome_modulation,
    generate_synthetic_bolus_day,
    get_default_hybrid_model,
    get_selectable_additives,
    load_additives,
    load_constraints,
    load_feeds,
    optimize_ration,
)

APP_VERSION = "v2.5"
UNAVAILABLE_TEXT = "Hesaplanamaz"
UNAVAILABLE_DETAIL = "Hesaplanamaz (veri/maliyet eksik)"
ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
NAV_VIEWS = (
    "Ana Panel",
    "Rasyon Optimizasyonu",
    "Doğal Katkılar & Ekonomi",
    "Mikrobiyom & Canlı Bolus",
    "Hibrit ML & Reçete",
)
YEAST_CFU_OPTIONS: dict[str, float] = {
    "Standart Konsantre (1.0×10¹⁰ CFU/g — üst sınır 10.0 g/gün)": 1.0e10,
    "Yüksek Potensli (2.0×10¹⁰ CFU/g — üst sınır 5.0 g/gün)": 2.0e10,
    "Ultra Konsantre (5.0×10¹⁰ CFU/g — üst sınır 2.0 g/gün)": 5.0e10,
}

# Palette tokens (paired with .streamlit/config.toml)
BG_CANVAS = "#090D16"
BG_SURFACE = "#0E1525"
BG_ELEVATED = "#131C31"
BORDER_SUBTLE = "rgba(148, 163, 184, 0.14)"
ACCENT_GREEN = "#22C55E"
ACCENT_CYAN = "#38BDF8"
ACCENT_AMBER = "#F59E0B"
ACCENT_RED = "#EF4444"
TEXT_PRIMARY = "#F8FAFC"
TEXT_MUTED = "#94A3B8"

st.set_page_config(
    page_title="RumenMetan AI — Biotech SaaS Karar Destek",
    page_icon="🐄",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_biotech_css() -> None:
    st.markdown(
        f"""
        <style>
        .stApp {{
            background: radial-gradient(circle at 12% 0%, rgba(34,197,94,0.06), transparent 36%),
                        radial-gradient(circle at 90% 8%, rgba(56,189,248,0.05), transparent 32%),
                        {BG_CANVAS};
            color: {TEXT_PRIMARY};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {BG_SURFACE};
            border-right: 1px solid {BORDER_SUBTLE};
        }}
        .block-container {{
            padding: 1.5rem 2.2rem 2.4rem 2.2rem !important;
            max-width: 1440px;
        }}
        .rm-spacer {{
            height: 24px;
            width: 100%;
        }}
        .rm-spacer-sm {{
            height: 14px;
            width: 100%;
        }}
        .rm-hero {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            background: linear-gradient(135deg, {BG_SURFACE} 0%, {BG_ELEVATED} 100%);
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 14px;
            padding: 1.05rem 1.35rem;
            margin-bottom: 24px;
        }}
        .rm-hero-title {{
            margin: 0;
            font-size: 1.48rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {TEXT_PRIMARY};
        }}
        .rm-hero-sub {{
            margin: 0.22rem 0 0 0;
            font-size: 0.85rem;
            color: {TEXT_MUTED};
        }}
        .rm-badges {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            align-items: center;
        }}
        .rm-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.32rem 0.72rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            border: 1px solid {BORDER_SUBTLE};
            background: {BG_ELEVATED};
            color: {TEXT_PRIMARY};
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }}
        .rm-badge-green {{
            border-color: rgba(34, 197, 94, 0.38);
            background: rgba(34, 197, 94, 0.12);
            color: #86EFAC;
        }}
        .rm-badge-red {{
            border-color: rgba(239, 68, 68, 0.45);
            background: rgba(239, 68, 68, 0.14);
            color: #FCA5A5;
        }}
        .rm-badge-cyan {{
            border-color: rgba(56, 189, 248, 0.38);
            background: rgba(56, 189, 248, 0.11);
            color: #7DD3FC;
        }}
        .rm-badge-amber {{
            border-color: rgba(245, 158, 11, 0.42);
            background: rgba(245, 158, 11, 0.13);
            color: #FCD34D;
        }}
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE} !important;
            border-radius: 14px !important;
            padding: 18px 20px !important;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.20);
        }}
        div[data-testid="stMetric"] {{
            background: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 14px;
            min-height: 112px;
            padding: 18px 20px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.18);
            overflow: visible;
        }}
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] > div,
        div[data-testid="stMetricLabel"] p {{
            color: {TEXT_MUTED};
            font-size: 0.80rem !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }}
        div[data-testid="stMetricValue"] {{
            font-size: clamp(1.30rem, 1.6vw, 1.60rem) !important;
            line-height: 1.2 !important;
            font-variant-numeric: tabular-nums;
            color: {TEXT_PRIMARY};
            font-weight: 700;
        }}
        div[data-testid="stMetricValue"] > div {{
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
            overflow-wrap: anywhere;
        }}
        div[data-testid="stMetricDelta"] > div {{
            font-size: 0.78rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }}
        .rm-brand {{
            font-size: 1.24rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {TEXT_PRIMARY};
            margin-bottom: 0.15rem;
        }}
        .rm-brand-accent {{
            color: {ACCENT_GREEN};
        }}
        .rm-section-label {{
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: {TEXT_MUTED};
            margin: 0.9rem 0 0.35rem 0;
        }}
        .rm-card-title {{
            font-size: 0.98rem;
            font-weight: 650;
            color: {TEXT_PRIMARY};
            margin: 0 0 0.65rem 0;
            letter-spacing: -0.01em;
        }}
        .rm-status-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            padding: 7px 0;
            border-bottom: 1px solid rgba(148, 163, 184, 0.10);
            font-size: 0.84rem;
            font-variant-numeric: tabular-nums;
        }}
        .rm-status-row:last-child {{
            border-bottom: none;
        }}
        .rm-status-key {{
            color: {TEXT_MUTED};
        }}
        .rm-status-ok {{ color: #86EFAC; font-weight: 600; }}
        .rm-status-warn {{ color: #FCD34D; font-weight: 600; }}
        .rm-status-bad {{ color: #FCA5A5; font-weight: 600; }}
        .rm-alert-card {{
            background: {BG_ELEVATED};
            border: 1px solid {BORDER_SUBTLE};
            border-left: 3px solid {ACCENT_CYAN};
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 10px;
            font-size: 0.85rem;
            line-height: 1.5;
            color: #CBD5E1;
        }}
        .rm-alert-card:last-child {{
            margin-bottom: 0;
        }}
        .rm-alert-card-danger {{
            border-left-color: {ACCENT_RED};
            background: rgba(239, 68, 68, 0.09);
            border-color: rgba(239, 68, 68, 0.30);
            color: #FECACA;
        }}
        .rm-alert-card-warning {{
            border-left-color: {ACCENT_AMBER};
            background: rgba(245, 158, 11, 0.09);
            border-color: rgba(245, 158, 11, 0.28);
            color: #FDE68A;
        }}
        .rm-alert-card-success {{
            border-left-color: {ACCENT_GREEN};
            background: rgba(34, 197, 94, 0.08);
            border-color: rgba(34, 197, 94, 0.25);
            color: #BBF7D0;
        }}
        .rm-alert-title {{
            font-weight: 650;
            color: {TEXT_PRIMARY};
            margin-bottom: 3px;
            font-size: 0.86rem;
        }}
        .rm-callout {{
            background: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-left: 3px solid {ACCENT_CYAN};
            border-radius: 10px;
            padding: 14px 16px;
            margin-bottom: 16px;
            font-size: 0.86rem;
            line-height: 1.5;
            color: #CBD5E1;
        }}
        .rm-callout-danger {{
            border-left-color: {ACCENT_RED};
            background: rgba(239, 68, 68, 0.09);
            border-color: rgba(239, 68, 68, 0.32);
            color: #FECACA;
        }}
        .rm-footer {{
            margin-top: 28px;
            padding-top: 14px;
            border-top: 1px solid {BORDER_SUBTLE};
            font-size: 0.78rem;
            color: {TEXT_MUTED};
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            gap: 8px;
        }}
        .rm-summary-line {{
            font-size: 0.83rem;
            color: #CBD5E1;
            margin-top: 6px;
            font-variant-numeric: tabular-nums;
        }}
        div[data-testid="stDataFrame"] {{
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 10px;
            overflow: hidden;
        }}
        .stButton > button, .stDownloadButton > button {{
            border-radius: 10px;
            border: 1px solid {BORDER_SUBTLE};
            background: {BG_ELEVATED};
            color: {TEXT_PRIMARY};
            padding: 0.45rem 0.55rem;
            transition: border-color 150ms ease, background 150ms ease;
        }}
        .stDownloadButton > button p {{
            font-size: 0.82rem !important;
            white-space: nowrap !important;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: rgba(34, 197, 94, 0.6);
            background: rgba(34, 197, 94, 0.12);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _spacer(small: bool = False) -> None:
    cls = "rm-spacer-sm" if small else "rm-spacer"
    st.markdown(f'<div class="{cls}"></div>', unsafe_allow_html=True)


def _card_title(text: str) -> None:
    st.markdown(f'<div class="rm-card-title">{html.escape(text)}</div>', unsafe_allow_html=True)


def _render_alert_card(title: str, body: str, variant: str = "info") -> None:
    cls = "rm-alert-card"
    if variant in ("danger", "warning", "success"):
        cls = f"{cls} rm-alert-card-{variant}"
    st.markdown(
        f'<div class="{cls}"><div class="rm-alert-title">{html.escape(title)}</div>'
        f'<div>{html.escape(body)}</div></div>',
        unsafe_allow_html=True,
    )


def _render_footer() -> None:
    st.markdown(
        f"""
        <div class="rm-footer">
            <span>RumenMetan AI {APP_VERSION} · NASEM (2021) · Niu vd. (2018) · IPCC (2019) Tier 2 · Plaizier &amp; Zebeli SARA</span>
            <span>Veteriner ve zooteknist karar desteği — laboratuvar ölçümü yerine geçmez.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _style_plotly(fig: go.Figure, title: str | None = None, height: int = 360) -> go.Figure:
    layout_kwargs: dict[str, Any] = {
        "template": "plotly_dark",
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": dict(color="#E2E8F0", size=12),
        "height": height,
        "margin": dict(l=50, r=24, t=58 if title else 36, b=48),
        "legend": dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
    }
    if title:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(size=14, color=TEXT_PRIMARY),
            x=0.01,
            y=0.97,
            yanchor="top",
        )
    else:
        layout_kwargs["title"] = None
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor="rgba(148,163,184,0.10)",
        zerolinecolor="rgba(148,163,184,0.2)",
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor="rgba(148,163,184,0.10)",
        zerolinecolor="rgba(148,163,184,0.2)",
        automargin=True,
    )
    return fig


@st.cache_data
def cached_load_feeds() -> pd.DataFrame:
    return load_feeds()


@st.cache_data
def cached_load_additives() -> dict[str, Any]:
    return load_additives()


@st.cache_data
def cached_load_constraints() -> dict[str, Any]:
    return load_constraints()


@st.cache_resource
def cached_hybrid_model():
    return get_default_hybrid_model()


@st.cache_data
def cached_pareto_points(
    bw_kg: float,
    milk_L: float,
    milk_fat_pct: float,
    milk_protein_pct: float,
    dim: int,
    safety_margin_pct: float,
) -> list[dict[str, Any]]:
    feeds_df = cached_load_feeds()
    constraints = cached_load_constraints()
    profile = AnimalProfile(
        bw_kg=bw_kg,
        milk_L=milk_L,
        milk_fat_pct=milk_fat_pct,
        milk_protein_pct=milk_protein_pct,
        dim=dim,
    )
    points: list[dict[str, Any]] = []
    for a_val in ALPHA_GRID:
        res = optimize_ration(
            animal_profile=profile,
            feeds_df=feeds_df,
            constraints=constraints,
            alpha=float(a_val),
            safety_margin_pct=float(safety_margin_pct),
        )
        if res["feasible"] and res["ration_stats"] is not None and res["methane"] is not None:
            points.append(
                {
                    "alpha": float(a_val),
                    "cost_tl": float(res["ration_stats"]["maliyet_tl_gun"]),
                    "ch4_g": float(res["methane"]["niu_eu_animal_c"]["ch4_g_day"]),
                }
            )
    return points


def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "active_view": "Ana Panel",
        "work_mode": "tr_saha",
        "bw_kg": 650.0,
        "milk_L": 30.0,
        "milk_fat_pct": 3.8,
        "milk_protein_pct": 3.2,
        "dim": 100,
        "herd_size": 100,
        "milk_price_tl_L": 17.5,
        "safety_margin_pct": 0.0,
        "alpha": 0.5,
        "selected_additives": ["kondanse_tanenler_ct"],
        "tannin_cost_tier": "saf_ozut",
        "yeast_cfu_label": next(iter(YEAST_CFU_OPTIONS.keys())),
        "bolus_scenario": "saglikli",
        "sensor_location": "retikuler",
        "dose_asparagopsis_kirmizi_deniz_yosunu": 14.7,
        "dose_kondanse_tanenler_ct": 15.0,
        "dose_esansiyel_yag_karisimlari_eo": 45.0,
        "dose_saccharomyces_cerevisiae_canli_maya": 5.0,
        "dose_cok_suslu_bakteriyel_probiyotikler_dfm_b": 5.0,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _apply_scenario_standard() -> None:
    st.session_state["work_mode"] = "tr_saha"
    st.session_state["bw_kg"] = 650.0
    st.session_state["milk_L"] = 30.0
    st.session_state["milk_fat_pct"] = 3.8
    st.session_state["milk_protein_pct"] = 3.2
    st.session_state["dim"] = 100
    st.session_state["herd_size"] = 100
    st.session_state["milk_price_tl_L"] = 17.5
    st.session_state["safety_margin_pct"] = 0.0
    st.session_state["alpha"] = 0.5
    st.session_state["selected_additives"] = ["kondanse_tanenler_ct"]
    st.session_state["tannin_cost_tier"] = "saf_ozut"
    st.session_state["dose_kondanse_tanenler_ct"] = 15.0
    st.session_state["bolus_scenario"] = "saglikli"


def _apply_scenario_high_yield() -> None:
    st.session_state["work_mode"] = "tr_saha"
    st.session_state["bw_kg"] = 680.0
    st.session_state["milk_L"] = 42.0
    st.session_state["milk_fat_pct"] = 3.6
    st.session_state["milk_protein_pct"] = 3.1
    st.session_state["dim"] = 85
    st.session_state["herd_size"] = 150
    st.session_state["milk_price_tl_L"] = 17.5
    st.session_state["safety_margin_pct"] = 2.0
    st.session_state["alpha"] = 0.25
    st.session_state["selected_additives"] = [
        "saccharomyces_cerevisiae_canli_maya",
        "esansiyel_yag_karisimlari_eo",
    ]
    st.session_state["yeast_cfu_label"] = next(iter(YEAST_CFU_OPTIONS.keys()))
    st.session_state["dose_saccharomyces_cerevisiae_canli_maya"] = 5.0
    st.session_state["dose_esansiyel_yag_karisimlari_eo"] = 45.0
    st.session_state["bolus_scenario"] = "sinirda_sara"


def _apply_scenario_rd_max_mitigation() -> None:
    st.session_state["work_mode"] = "arge_simulasyon"
    st.session_state["bw_kg"] = 650.0
    st.session_state["milk_L"] = 30.0
    st.session_state["milk_fat_pct"] = 3.8
    st.session_state["milk_protein_pct"] = 3.2
    st.session_state["dim"] = 100
    st.session_state["herd_size"] = 100
    st.session_state["milk_price_tl_L"] = 17.5
    st.session_state["safety_margin_pct"] = 0.0
    st.session_state["alpha"] = 1.0
    st.session_state["selected_additives"] = [
        "asparagopsis_kirmizi_deniz_yosunu",
        "kondanse_tanenler_ct",
    ]
    st.session_state["tannin_cost_tier"] = "saf_ozut"
    st.session_state["dose_asparagopsis_kirmizi_deniz_yosunu"] = 14.7
    st.session_state["dose_kondanse_tanenler_ct"] = 30.0
    st.session_state["bolus_scenario"] = "saglikli"


def _clamp_state_value(key: str, min_val: float, max_val: float) -> None:
    if key in st.session_state:
        current = float(st.session_state[key])
        if current < min_val:
            st.session_state[key] = float(min_val)
        elif current > max_val:
            st.session_state[key] = float(max_val)


def _fmt_metric(
    val: float | None,
    fmt: str = ".2f",
    suffix: str = "",
    unavailable: str = UNAVAILABLE_DETAIL,
) -> str:
    if val is None:
        return unavailable
    return f"{float(val):{fmt}}{suffix}"


def _build_tmr_dataframe(opt_result: dict[str, Any], feeds_df: pd.DataFrame) -> pd.DataFrame:
    lookup = feeds_df.set_index("yem_adi")
    rows: list[dict[str, Any]] = []
    total_km = 0.0
    for feed_name, raw_km in opt_result["ration_km"].items():
        km_kg = float(raw_km)
        if km_kg <= 1e-9:
            continue
        info = lookup.loc[feed_name]
        km_pct = float(info["km_yuzde"])
        price_yas = float(info["fiyat_tl_kg_yas"])
        yas_kg = km_kg / (km_pct / 100.0)
        rows.append(
            {
                "Hammadde": feed_name,
                "Tür": str(info["tur"]),
                "KM (%)": km_pct,
                "KM (kg/gün)": km_kg,
                "Yaş (kg/gün)": yas_kg,
                "Fiyat Yaş (TL/kg)": price_yas,
                "Maliyet (TL/gün)": yas_kg * price_yas,
            }
        )
        total_km += km_kg
    for r in rows:
        r["KM Payı (%)"] = (r["KM (kg/gün)"] / total_km * 100.0) if total_km > 0.0 else 0.0
    return pd.DataFrame(rows).sort_values("KM (kg/gün)", ascending=False).reset_index(drop=True)


def _validate_additive_selection(
    selected_raw: list[str],
    selectable_additives: dict[str, dict[str, Any]],
) -> str | None:
    if len(selected_raw) > 2:
        return (
            "Aynı anda en fazla 2 farklı ana gruptan katkı maddesi seçilebilir. "
            "Lütfen seçimi 2 veya daha az katkıya indiriniz."
        )
    seen_groups: dict[str, str] = {}
    for aid in selected_raw:
        grp = str(selectable_additives[aid]["ana_grup_kodu"])
        if grp in seen_groups:
            return (
                f"Aynı ana gruptan ('{grp}') birden fazla katkı seçilemez: "
                f"{selectable_additives[seen_groups[grp]]['ad_tr']} ve "
                f"{selectable_additives[aid]['ad_tr']}."
            )
        seen_groups[grp] = aid
    return None


def _sanitize_additive_state(
    mode: str,
    selectable_additives: dict[str, dict[str, Any]],
) -> list[str]:
    if mode == "tr_saha":
        available_ids = [
            aid for aid, info in selectable_additives.items() if bool(info["tr_ruhsatli"])
        ]
    else:
        available_ids = list(selectable_additives.keys())

    st.session_state["selected_additives"] = [
        aid for aid in st.session_state["selected_additives"] if aid in available_ids
    ]
    ct_max = 30.0 if mode == "tr_saha" else 55.0
    _clamp_state_value("dose_kondanse_tanenler_ct", 0.0, ct_max)
    _clamp_state_value("dose_asparagopsis_kirmizi_deniz_yosunu", 0.0, 25.0)
    _clamp_state_value("dose_esansiyel_yag_karisimlari_eo", 0.0, 400.0)
    _clamp_state_value("dose_cok_suslu_bakteriyel_probiyotikler_dfm_b", 0.0, 50.0)

    yeast_cfu = float(YEAST_CFU_OPTIONS[st.session_state["yeast_cfu_label"]])
    _clamp_state_value("dose_saccharomyces_cerevisiae_canli_maya", 0.0, 1.0e11 / yeast_cfu)
    return available_ids


def _collect_doses_from_state(selected_ids: list[str]) -> tuple[dict[str, float], str, float | None]:
    custom_doses: dict[str, float] = {}
    tannin_cost_tier = str(st.session_state["tannin_cost_tier"])
    live_yeast_cfu_per_gram: float | None = None
    for aid in selected_ids:
        if aid == "kondanse_tanenler_ct":
            custom_doses[aid] = float(st.session_state["dose_kondanse_tanenler_ct"])
        elif aid == "asparagopsis_kirmizi_deniz_yosunu":
            custom_doses[aid] = float(st.session_state["dose_asparagopsis_kirmizi_deniz_yosunu"])
        elif aid == "esansiyel_yag_karisimlari_eo":
            custom_doses[aid] = float(st.session_state["dose_esansiyel_yag_karisimlari_eo"])
        elif aid == "saccharomyces_cerevisiae_canli_maya":
            live_yeast_cfu_per_gram = float(YEAST_CFU_OPTIONS[st.session_state["yeast_cfu_label"]])
            custom_doses[aid] = float(st.session_state["dose_saccharomyces_cerevisiae_canli_maya"])
        elif aid == "cok_suslu_bakteriyel_probiyotikler_dfm":
            custom_doses[aid] = float(st.session_state["dose_cok_suslu_bakteriyel_probiyotikler_dfm_b"]) * 1.0e9
    return custom_doses, tannin_cost_tier, live_yeast_cfu_per_gram


def _render_infeasible_notice(opt_result: dict[str, Any], context_label: str) -> None:
    st.warning(
        f"**{context_label} devre dışı:** Mevcut parametrelerle uygun (feasible) bir rasyon "
        "çözümü bulunamadı. Lütfen sol panelden güvenlik payını, süt verimini veya `alpha` "
        "ayarlarını gevşetip tekrar deneyiniz."
    )
    if opt_result.get("message"):
        st.caption(opt_result["message"])


def _render_hero_header(
    active_view: str,
    mode: str,
    profile: AnimalProfile,
    herd_size: int,
) -> None:
    mode_badge_cls = "rm-badge-green" if mode == "tr_saha" else "rm-badge-red"
    mode_text = "TR Ruhsatlı Saha" if mode == "tr_saha" else "Ar-Ge Simülasyon"
    st.markdown(
        f"""
        <div class="rm-hero">
            <div>
                <h1 class="rm-hero-title">{html.escape(active_view)}</h1>
                <p class="rm-hero-sub">
                    RumenMetan AI · {APP_VERSION} — Rumen Mikrobiyomu Modülasyonu &amp; Metan Azaltma Platformu
                </p>
            </div>
            <div class="rm-badges">
                <span class="rm-badge {mode_badge_cls}">{mode_text}</span>
                <span class="rm-badge rm-badge-cyan">{profile.bw_kg:.0f} kg · {profile.milk_L:.1f} L/gün · {herd_size} baş</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if mode == "arge_simulasyon":
        st.markdown(
            """
            <div class="rm-callout rm-callout-danger">
                <strong>Ar-Ge Simülasyon Modu Aktif:</strong> Türkiye'de ruhsatsız (ör. Asparagopsis spp.)
                veya önerilen saha dozunun üzerindeki deneysel katkılar yalnızca akademik simülasyon
                amaçlıdır; otomatik saha önerisi olarak kullanılamaz.
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_download_pair(
    animal_profile: AnimalProfile,
    opt_result: dict[str, Any],
    feeds_df: pd.DataFrame,
    additive_result: dict[str, Any] | None,
    herd_result: dict[str, Any] | None,
    microbiome_result: dict[str, Any] | None,
    ml_result: dict[str, Any] | None,
    mode: str,
    key_prefix: str,
    pdf_label: str = "📄 PDF Reçete İndir",
    csv_label: str = "📥 CSV İndir",
) -> None:
    csv_bytes = build_ration_csv_bytes(
        opt_result=opt_result,
        feeds_df=feeds_df,
        additive_result=additive_result,
        herd_result=herd_result,
    )
    pdf_bytes = build_prescription_pdf_bytes(
        animal_profile=animal_profile,
        opt_result=opt_result,
        feeds_df=feeds_df,
        additive_result=additive_result,
        herd_result=herd_result,
        microbiome_result=microbiome_result,
        ml_result=ml_result,
        mode=mode,
    )
    d1, d2 = st.columns([1.45, 1.0], gap="small")
    with d1:
        st.download_button(
            label=pdf_label,
            data=pdf_bytes,
            file_name=f"rumenmetan_recete_{mode}.pdf",
            mime="application/pdf",
            use_container_width=True,
            key=f"{key_prefix}_pdf",
        )
    with d2:
        st.download_button(
            label=csv_label,
            data=csv_bytes,
            file_name=f"rumenmetan_rasyon_{mode}.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{key_prefix}_csv",
        )


def _make_pareto_figure(
    pareto_pts: list[dict[str, Any]],
    current_cost: float,
    current_ch4: float,
    alpha: float,
    height: int = 360,
    show_title: bool = False,
) -> go.Figure:
    fig = go.Figure()
    if pareto_pts:
        p_df = pd.DataFrame(pareto_pts)
        fig.add_trace(
            go.Scatter(
                x=p_df["cost_tl"],
                y=p_df["ch4_g"],
                mode="lines+markers",
                name="Pareto Noktaları",
                customdata=p_df["alpha"],
                hovertemplate=(
                    "α=%{customdata:.2f}<br>"
                    "Maliyet: %{x:.2f} TL/baş/gün<br>"
                    "Bazal CH₄: %{y:.1f} g/gün<extra></extra>"
                ),
                line=dict(color=ACCENT_GREEN, width=2.4),
                marker=dict(size=9, color=ACCENT_CYAN),
            )
        )

        clusters: list[dict[str, Any]] = []
        for pt in pareto_pts:
            cx = float(pt["cost_tl"])
            cy = float(pt["ch4_g"])
            ca = float(pt["alpha"])
            matched = None
            for cl in clusters:
                if abs(cx - cl["x"]) <= 1.5 and abs(cy - cl["y"]) <= 2.0:
                    matched = cl
                    break
            if matched is None:
                clusters.append({"x": cx, "y": cy, "xs": [cx], "ys": [cy], "alphas": [ca]})
            else:
                matched["xs"].append(cx)
                matched["ys"].append(cy)
                matched["alphas"].append(ca)
                matched["x"] = sum(matched["xs"]) / len(matched["xs"])
                matched["y"] = sum(matched["ys"]) / len(matched["ys"])

        n_cl = len(clusters)
        for idx, cl in enumerate(clusters):
            lbl_text = "α=" + ", ".join(f"{a:.2f}" for a in cl["alphas"])
            if n_cl == 1:
                xshift, yshift, xanchor, yanchor = 0, 22, "center", "bottom"
            elif idx == 0:
                xshift, yshift, xanchor, yanchor = 14, 10, "left", "bottom"
            elif idx == n_cl - 1:
                xshift, yshift, xanchor, yanchor = -8, 16, "right", "bottom"
            elif idx % 2 == 1:
                xshift, yshift, xanchor, yanchor = 14, 14, "left", "bottom"
            else:
                xshift, yshift, xanchor, yanchor = -14, -16, "right", "top"
            fig.add_annotation(
                x=cl["x"],
                y=cl["y"],
                text=lbl_text,
                showarrow=False,
                xshift=xshift,
                yshift=yshift,
                xanchor=xanchor,
                yanchor=yanchor,
                font=dict(size=11, color="#E2E8F0"),
                bgcolor="rgba(14, 21, 37, 0.78)",
                borderpad=2,
            )

        all_x = [float(p["cost_tl"]) for p in pareto_pts] + [float(current_cost)]
        all_y = [float(p["ch4_g"]) for p in pareto_pts] + [float(current_ch4)]
        x_span = max(all_x) - min(all_x)
        y_span = max(all_y) - min(all_y)
        if x_span > 0:
            x_pad = x_span * 0.16
            fig.update_xaxes(range=[min(all_x) - x_pad, max(all_x) + x_pad])
        if y_span > 0:
            y_pad = y_span * 0.22
            fig.update_yaxes(range=[min(all_y) - y_pad, max(all_y) + y_pad])

    fig.add_trace(
        go.Scatter(
            x=[current_cost],
            y=[current_ch4],
            mode="markers",
            name=f"Seçili α={alpha:.2f}",
            hovertemplate=(
                f"Seçili α={alpha:.2f}<br>"
                "Maliyet: %{x:.2f} TL/baş/gün<br>"
                "Bazal CH₄: %{y:.1f} g/gün<extra></extra>"
            ),
            marker=dict(size=14, color=ACCENT_RED, symbol="diamond"),
        )
    )
    fig.update_xaxes(title_text="Günlük Yem Maliyeti (TL/baş/gün)", automargin=True)
    fig.update_yaxes(title_text="Bazal CH₄ (Niu Eq. 23, g/gün)", automargin=True)
    fig = _style_plotly(
        fig,
        title="Maliyet – Metan Değiş Tokuşu" if show_title else None,
        height=height,
    )
    fig.update_layout(
        margin=dict(t=72 if show_title else 36, b=48, l=50, r=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            font=dict(size=11),
            bgcolor="rgba(0,0,0,0)",
        ),
    )
    return fig


def _make_scorecard_donut(passed_hard: int, total_hard: int, height: int = 210) -> go.Figure:
    failed_hard = max(0, total_hard - passed_hard)
    if total_hard <= 0:
        values = [1]
        labels = ["Veri yok"]
        colors = ["#334155"]
    else:
        values = [passed_hard, failed_hard]
        labels = ["Uygun", "İhlal"]
        colors = [ACCENT_GREEN, ACCENT_RED]

    fig = go.Figure(
        data=[
            go.Pie(
                values=values,
                labels=labels,
                hole=0.72,
                sort=False,
                direction="clockwise",
                textinfo="none",
                hoverinfo="label+value",
                marker=dict(
                    colors=colors,
                    line=dict(color=BG_SURFACE, width=0 if failed_hard == 0 else 2),
                ),
            )
        ]
    )
    center_color = TEXT_PRIMARY if failed_hard == 0 else "#FCA5A5"
    fig.add_annotation(
        x=0.5,
        y=0.5,
        text=(
            f"<b>{passed_hard}/{total_hard}</b>"
            f"<br><span style='font-size:12px;color:{TEXT_MUTED}'>Uygun</span>"
        ),
        showarrow=False,
        font=dict(size=24, color=center_color),
        align="center",
    )
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(t=6, b=6, l=6, r=6),
        showlegend=False,
    )
    return fig


def _make_econ_bar_figure(
    additive_result: dict[str, Any],
    herd_result: dict[str, Any],
    height: int = 260,
    show_title: bool = False,
) -> go.Figure:
    add_cost_val = additive_result.get("toplam_katki_maliyeti_tl_gun")
    econ_labels = ["DMI Yem Etkisi", "Süt Gelir Etkisi"]
    econ_vals = [
        float(herd_result["gunluk_dmi_yem_etkisi_bas_tl"]),
        float(herd_result["gunluk_sut_gelir_kaybi_bas_tl"]),
    ]
    if add_cost_val is not None:
        econ_labels.insert(0, "Katkı Maliyeti")
        econ_vals.insert(0, float(add_cost_val))
    if herd_result.get("gunluk_net_ekonomik_maliyet_bas_tl") is not None:
        econ_labels.append("Net Etki (baş)")
        econ_vals.append(float(herd_result["gunluk_net_ekonomik_maliyet_bas_tl"]))

    fig = go.Figure(
        data=[
            go.Bar(
                x=econ_labels,
                y=econ_vals,
                marker_color=[ACCENT_RED if v > 0 else ACCENT_GREEN for v in econ_vals],
                text=[f"{v:+.2f}" for v in econ_vals],
                textposition="outside",
                cliponaxis=False,
            )
        ]
    )
    fig.update_yaxes(title_text="TL / baş / gün")
    fig.update_xaxes(tickangle=0)
    fig = _style_plotly(
        fig,
        title="Günlük Ekonomik Bileşenler (+ Maliyet / - Kazanç)" if show_title else None,
        height=height,
    )
    fig.update_layout(showlegend=False, margin=dict(t=64 if show_title else 34, b=46, l=50, r=20))
    return fig


def _make_microbiome_bar_figure(microbiome_result: dict[str, Any], height: int = 260) -> go.Figure:
    fg = microbiome_result["fonksiyonel_gruplar"]
    labels = [
        "Metanojenik Arkeler",
        "Selülolitik Bakteriler",
        "Laktat & Propiyonat",
        "Protozoa & Proteoliz",
    ]
    keys = [
        "metanojenik_arkeler",
        "selulolitik_bakteriler",
        "laktat_kullanicilari_ve_propiyonat",
        "protozoa_ve_proteoliz_dengesi",
    ]
    scores = [float(fg[k]["skor"]) for k in keys]
    colors = [
        ACCENT_GREEN if s >= 65 else (ACCENT_CYAN if s >= 45 else ACCENT_AMBER)
        for s in scores
    ]
    fig = go.Figure(
        data=[
            go.Bar(
                x=scores,
                y=labels,
                orientation="h",
                marker_color=colors,
                text=[f"{s:.0f}/100" for s in scores],
                textposition="outside",
                cliponaxis=False,
            )
        ]
    )
    fig.update_xaxes(range=[0, 118], title_text="Skor (0–100)")
    fig.update_yaxes(autorange="reversed")
    fig = _style_plotly(fig, title=None, height=height)
    fig.update_layout(showlegend=False, margin=dict(t=24, b=44, l=12, r=28))
    return fig


def _make_model_comparison_figure(
    methane: dict[str, Any],
    ml_result: dict[str, Any],
    additive_result: dict[str, Any] | None = None,
    height: int = 380,
    show_title: bool = True,
) -> go.Figure:
    iv = ml_result["tahmin_araligi_80_pct"]
    labels = [
        "Niu<br>(2018)",
        f"IPCC<br>Ym=%{methane['ipcc_2019_tier2']['ym_pct']:.1f}",
        "NASEM<br>(2021)",
        "Hibrit ML<br>(%80)",
    ]
    vals = [
        float(methane["niu_eu_animal_c"]["ch4_g_day"]),
        float(methane["ipcc_2019_tier2"]["ch4_g_day"]),
        float(methane["nasem_2021_eq14_1a"]["ch4_g_day"]),
        float(ml_result["ml_ch4_g_gun"]),
    ]
    err_plus = [0.0, 0.0, 0.0, float(iv["ust_g_gun"] - ml_result["ml_ch4_g_gun"])]
    err_minus = [0.0, 0.0, 0.0, float(ml_result["ml_ch4_g_gun"] - iv["alt_g_gun"])]
    colors_list = ["#334155", "#475569", "#0EA5E9", ACCENT_CYAN]

    if additive_result is not None and additive_result.get("yeni_ch4_g_day") is not None:
        labels.append("Katkılı<br>Senaryo")
        vals.append(float(additive_result["yeni_ch4_g_day"]))
        err_plus.append(0.0)
        err_minus.append(0.0)
        colors_list.append(ACCENT_GREEN)

    y_max = max(v + ep for v, ep in zip(vals, err_plus))
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=vals,
                error_y=dict(type="data", symmetric=False, array=err_plus, arrayminus=err_minus),
                marker_color=colors_list,
            )
        ]
    )
    for lbl, v, ep in zip(labels, vals, err_plus):
        fig.add_annotation(
            x=lbl,
            y=v + ep,
            text=f"{v:.0f}",
            showarrow=False,
            yanchor="bottom",
            yshift=5,
            font=dict(size=12, color="#E2E8F0"),
        )
    fig.update_xaxes(tickangle=0, automargin=True)
    fig.update_yaxes(title_text="g CH₄ / baş / gün", range=[0, y_max * 1.18], automargin=True)
    title = None
    if show_title:
        title = (
            "Model Karşılaştırması & Katkılı CH₄ Senaryosu"
            if additive_result is not None
            else "4 Model Enterik CH₄ Karşılaştırması"
        )
    fig = _style_plotly(fig, title, height=height)
    fig.update_layout(margin=dict(l=54, r=24, t=58 if show_title else 34, b=64), showlegend=False)
    return fig


def main() -> None:
    _inject_biotech_css()
    _init_session_state()

    feeds_df = cached_load_feeds()
    additives_data = cached_load_additives()
    constraints = cached_load_constraints()
    selectable_additives = get_selectable_additives(additives_data)

    # Sidebar — minimal visible core + 3 collapsed expanders
    with st.sidebar:
        st.markdown(
            f'<div class="rm-brand">🐄 RumenMetan <span class="rm-brand-accent">AI</span></div>'
            f'<div style="color:{TEXT_MUTED};font-size:0.78rem;margin-bottom:0.85rem;">'
            f'Karar Destek · {APP_VERSION}</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="rm-section-label">Görünümler</div>', unsafe_allow_html=True)
        active_view = st.radio(
            "Navigasyon",
            options=list(NAV_VIEWS),
            label_visibility="collapsed",
            key="active_view",
        )

        st.markdown('<div class="rm-section-label">Çalışma Modu</div>', unsafe_allow_html=True)
        mode = st.radio(
            "Çalışma Modu",
            options=["tr_saha", "arge_simulasyon"],
            format_func=lambda m: "TR Ruhsatlı Saha" if m == "tr_saha" else "Ar-Ge",
            label_visibility="collapsed",
            key="work_mode",
        )

        st.markdown('<div class="rm-section-label">Ayarlar</div>', unsafe_allow_html=True)
        with st.expander("Hızlı Senaryolar", expanded=False):
            st.button(
                "Standart 30 L Holstein (Dengeli)",
                on_click=_apply_scenario_standard,
                use_container_width=True,
            )
            st.button(
                "Yüksek Verimli 42 L Sürü (SARA Hassas)",
                on_click=_apply_scenario_high_yield,
                use_container_width=True,
            )
            st.button(
                "Ar-Ge Maksimum Metan Azaltımı",
                on_click=_apply_scenario_rd_max_mitigation,
                use_container_width=True,
            )

        with st.expander("Hayvan & Sürü Profili", expanded=False):
            bw_kg = st.slider("Canlı Ağırlık (kg)", 520.0, 780.0, step=5.0, key="bw_kg")
            milk_L = st.slider("Günlük Süt Verimi (L/gün)", 15.0, 50.0, step=0.5, key="milk_L")
            milk_fat_pct = st.slider("Süt Yağı (%)", 3.0, 4.8, step=0.05, key="milk_fat_pct")
            milk_protein_pct = st.slider("Süt Proteini (%)", 2.8, 4.0, step=0.05, key="milk_protein_pct")
            dim = st.slider("Laktasyon Günü (DIM)", 1, 305, step=1, key="dim")
            herd_size = st.slider("Sürü Büyüklüğü (baş)", 10, 1000, step=10, key="herd_size")

        with st.expander("Optimizasyon & Ekonomi", expanded=False):
            alpha = st.slider(
                "Maliyet (0) ↔ Metan (1)",
                0.0,
                1.0,
                step=0.05,
                key="alpha",
            )
            safety_margin_pct = st.slider(
                "Güvenlik Payı (%)",
                0.0,
                5.0,
                step=0.5,
                key="safety_margin_pct",
                help="NEL, ME, DMI ve HP alt sınırlarını artırır; nişasta üst sınırını daraltır.",
            )
            milk_price_tl_L = st.number_input(
                "Çiğ Süt Satış Fiyatı (TL/L)",
                min_value=1.0,
                max_value=100.0,
                step=0.5,
                key="milk_price_tl_L",
            )

    # Sanitize additive state before widgets & compute
    available_additive_ids = _sanitize_additive_state(mode, selectable_additives)

    profile = AnimalProfile(
        bw_kg=float(bw_kg),
        milk_L=float(milk_L),
        milk_fat_pct=float(milk_fat_pct),
        milk_protein_pct=float(milk_protein_pct),
        dim=int(dim),
    )

    _render_hero_header(active_view, mode, profile, int(herd_size))

    # Core optimization (always computed live)
    opt_result = optimize_ration(
        animal_profile=profile,
        feeds_df=feeds_df,
        constraints=constraints,
        alpha=float(alpha),
        safety_margin_pct=float(safety_margin_pct),
    )

    # Interactive controls inside views 3 & 4 before downstream compute
    uploaded_bolus_error: str | None = None
    data_source_label = "Sentetik Demo Telemetri"
    bolus_data = generate_synthetic_bolus_day(scenario=st.session_state["bolus_scenario"], seed=42)
    ph_series: list[float] = bolus_data["ph_serisi"]
    temp_series: list[float] | None = bolus_data["sicaklik_c_serisi"]
    time_min: list[float] = bolus_data["zaman_dk"]
    sample_interval = float(bolus_data["orneklem_araligi_dk"])

    if active_view == "Mikrobiyom & Canlı Bolus":
        b_left, b_right = st.columns(2, gap="large")
        with b_left:
            st.selectbox(
                "Sentetik 24 Saatlik Bolus Senaryosu",
                options=["saglikli", "sinirda_sara", "siddetli_sara", "isi_stresi"],
                format_func=lambda s: {
                    "saglikli": "Sağlıklı Rumen",
                    "sinirda_sara": "Sınırda SARA (Orta Risk)",
                    "siddetli_sara": "Şiddetli SARA (Yüksek Risk)",
                    "isi_stresi": "Isı Stresi / Ateş",
                }[s],
                key="bolus_scenario",
            )
            st.selectbox(
                "Sensör Konumu",
                options=["retikuler", "rumen"],
                format_func=lambda loc: (
                    "Retiküler Bolus (Zebeli 2012)"
                    if loc == "retikuler"
                    else "Rumen İçi (Plaizier & Zebeli)"
                ),
                key="sensor_location",
            )
        with b_right:
            uploaded_csv = st.file_uploader(
                "Opsiyonel Bolus CSV ('ph' zorunlu, 'temp_c' opsiyonel)",
                type=["csv"],
            )
        _spacer(small=True)
        bolus_data = generate_synthetic_bolus_day(
            scenario=st.session_state["bolus_scenario"], seed=42
        )
        ph_series = bolus_data["ph_serisi"]
        temp_series = bolus_data["sicaklik_c_serisi"]
        time_min = bolus_data["zaman_dk"]
        sample_interval = float(bolus_data["orneklem_araligi_dk"])
        if uploaded_csv is not None:
            try:
                csv_df = pd.read_csv(io.BytesIO(uploaded_csv.getvalue()))
                if "ph" not in csv_df.columns:
                    raise ValueError("CSV dosyasında zorunlu 'ph' sütunu bulunamadı.")
                ph_series = csv_df["ph"].astype(float).tolist()
                temp_series = (
                    csv_df["temp_c"].astype(float).tolist()
                    if "temp_c" in csv_df.columns
                    else None
                )
                sample_interval = 10.0
                time_min = [i * sample_interval for i in range(len(ph_series))]
                data_source_label = f"Yüklenen CSV ({uploaded_csv.name})"
            except Exception as exc:
                uploaded_bolus_error = f"Bolus CSV dosyası okunamadı / doğrulanamadı: {exc}"

    sensor_location = str(st.session_state["sensor_location"])
    bolus_summary: dict[str, Any] | None = None
    anomaly_res: dict[str, Any] | None = None
    bolus_error: str | None = uploaded_bolus_error
    if bolus_error is None:
        try:
            bolus_summary = evaluate_bolus_sara_risk(
                ph_series=ph_series,
                temp_series=temp_series,
                sample_interval_minutes=sample_interval,
                sensor_location=sensor_location,
                constraints=constraints,
            )
            anomaly_res = detect_bolus_anomalies(ph_series=ph_series, temp_series=temp_series)
        except ValueError as exc:
            bolus_error = f"Bolus analizi yapılamadı: {exc}"

    additive_selection_error: str | None = None
    additive_compute_error: str | None = None
    if (
        active_view == "Doğal Katkılar & Ekonomi"
        and opt_result["feasible"]
        and opt_result["ration_stats"] is not None
    ):
        if mode == "tr_saha":
            st.markdown(
                """
                <div class="rm-callout">
                    <strong>Mevzuat Filtresi:</strong> Asparagopsis spp. (kırmızı deniz yosunu)
                    Türkiye/AB/ABD süt sığırı ruhsatına sahip olmadığından TR Ruhsatlı Saha Modunda
                    seçilemez. İncelemek için sol panelden <strong>Ar-Ge</strong> moduna geçiniz.
                </div>
                """,
                unsafe_allow_html=True,
            )
        selected_raw = st.multiselect(
            "Doğal Katkı Seçimi (Hristov vd. 2025 kuralı: en fazla 2 farklı ana grup)",
            options=available_additive_ids,
            format_func=lambda aid: (
                f"{selectable_additives[aid]['ad_tr']} "
                f"[{selectable_additives[aid]['ana_grup_kodu']}]"
            ),
            key="selected_additives",
        )
        additive_selection_error = _validate_additive_selection(selected_raw, selectable_additives)
        if not additive_selection_error and selected_raw:
            _spacer(small=True)
            dose_cols = st.columns(len(selected_raw), gap="large")
            for col, aid in zip(dose_cols, selected_raw):
                with col:
                    with st.container(border=True):
                        info = selectable_additives[aid]
                        _card_title(str(info["ad_tr"]))
                        if aid == "kondanse_tanenler_ct":
                            st.radio(
                                "CT Maliyet Referansı",
                                options=["saf_ozut", "ticari_karisim"],
                                format_func=lambda x: (
                                    "Saf Özüt (doğrulanmış aktif CT)"
                                    if x == "saf_ozut"
                                    else "Ticari Karışım (ölçeklenemez ref.)"
                                ),
                                key="tannin_cost_tier",
                            )
                            ct_max = 30.0 if mode == "tr_saha" else 55.0
                            _clamp_state_value("dose_kondanse_tanenler_ct", 0.0, ct_max)
                            ct_val = st.slider(
                                "CT Dozu (g CT / kg KM)",
                                min_value=0.0,
                                max_value=ct_max,
                                step=0.5,
                                key="dose_kondanse_tanenler_ct",
                            )
                            if mode == "arge_simulasyon" and ct_val > 30.0:
                                st.warning(
                                    "30.0 g CT/kg KM üzerindeki doz deneysel yüksek doz simülasyonudur."
                                )
                        elif aid == "asparagopsis_kirmizi_deniz_yosunu":
                            _clamp_state_value("dose_asparagopsis_kirmizi_deniz_yosunu", 0.0, 25.0)
                            st.slider(
                                "Bromoform Dozu (mg CHBr3 / kg KM)",
                                min_value=0.0,
                                max_value=25.0,
                                step=0.1,
                                key="dose_asparagopsis_kirmizi_deniz_yosunu",
                            )
                        elif aid == "esansiyel_yag_karisimlari_eo":
                            _clamp_state_value("dose_esansiyel_yag_karisimlari_eo", 0.0, 400.0)
                            st.slider(
                                "EO Dozu (mg EO / kg KM)",
                                min_value=0.0,
                                max_value=400.0,
                                step=1.0,
                                key="dose_esansiyel_yag_karisimlari_eo",
                            )
                        elif aid == "saccharomyces_cerevisiae_canli_maya":
                            yeast_label = st.selectbox(
                                "Canlı Maya Ürün Potensi (CFU/g)",
                                options=list(YEAST_CFU_OPTIONS.keys()),
                                key="yeast_cfu_label",
                            )
                            yeast_max_g = 1.0e11 / float(YEAST_CFU_OPTIONS[yeast_label])
                            _clamp_state_value(
                                "dose_saccharomyces_cerevisiae_canli_maya", 0.0, yeast_max_g
                            )
                            st.slider(
                                f"Canlı Maya Dozu (g/baş/gün, maks {yeast_max_g:.1f} g)",
                                min_value=0.0,
                                max_value=float(yeast_max_g),
                                step=0.1,
                                key="dose_saccharomyces_cerevisiae_canli_maya",
                            )
                        elif aid == "cok_suslu_bakteriyel_probiyotikler_dfm":
                            _clamp_state_value(
                                "dose_cok_suslu_bakteriyel_probiyotikler_dfm_b", 0.0, 50.0
                            )
                            st.slider(
                                "DFM Dozu (×10⁹ CFU / baş / gün)",
                                min_value=0.0,
                                max_value=50.0,
                                step=0.5,
                                key="dose_cok_suslu_bakteriyel_probiyotikler_dfm_b",
                            )
            _spacer()

    # Downstream live computations (ONLY when feasible=True)
    additive_result: dict[str, Any] | None = None
    herd_result: dict[str, Any] | None = None
    microbiome_result: dict[str, Any] | None = None
    ml_result: dict[str, Any] | None = None
    pareto_pts: list[dict[str, Any]] = []

    if opt_result["feasible"] and opt_result["ration_stats"] is not None:
        stats = opt_result["ration_stats"]
        methane = opt_result["methane"]
        base_ch4 = float(methane["niu_eu_animal_c"]["ch4_g_day"])

        pareto_pts = cached_pareto_points(
            float(bw_kg),
            float(milk_L),
            float(milk_fat_pct),
            float(milk_protein_pct),
            int(dim),
            float(safety_margin_pct),
        )

        selected_ids = list(st.session_state["selected_additives"])
        additive_selection_error = _validate_additive_selection(selected_ids, selectable_additives)
        if additive_selection_error is None:
            custom_doses, tannin_cost_tier, live_yeast_cfu = _collect_doses_from_state(selected_ids)
            try:
                scen = evaluate_additive_herd_scenario(
                    base_ch4_g_day=base_ch4,
                    ration_stats=stats,
                    animal_profile=profile,
                    selected_ids=selected_ids,
                    mode=mode,
                    custom_doses=custom_doses if custom_doses else None,
                    tannin_cost_tier=tannin_cost_tier,
                    herd_size=int(herd_size),
                    milk_price_tl_L=float(milk_price_tl_L),
                    additives_data=additives_data,
                    live_yeast_cfu_per_gram=live_yeast_cfu,
                )
                additive_result = scen["katki_sonucu"]
                herd_result = scen["suru_ekonomisi"]
            except ValueError as exc:
                additive_compute_error = f"Katkı hesaplama engeli: {exc}"

        microbiome_result = evaluate_microbiome_modulation(
            ration_stats=stats,
            additive_result=additive_result,
            bolus_summary=bolus_summary,
        )

        mean_ph_for_ml = (
            float(bolus_summary["ph_istatistikleri"]["ortalama"])
            if bolus_summary is not None
            else 6.20
        )
        ml_result = cached_hybrid_model().predict(
            ration_stats=stats,
            animal_profile=profile,
            mean_rumen_ph=mean_ph_for_ml,
        )

    # =========================================================================
    # GÖRÜNÜM 1 — Ana Panel (Ferah 2 Sütunlu Yerleşim)
    # =========================================================================
    if active_view == "Ana Panel":
        if not opt_result["feasible"] or opt_result["ration_stats"] is None:
            _render_infeasible_notice(opt_result, "Ana Panel rasyon özeti")
            bounds_rows = [
                {"Kısıt": k, "Alt Sınır": round(v[0], 3), "Üst Sınır": round(v[1], 3)}
                for k, v in opt_result["applied_bounds"].items()
            ]
            st.dataframe(pd.DataFrame(bounds_rows), use_container_width=True, hide_index=True)
        else:
            stats = opt_result["ration_stats"]
            methane = opt_result["methane"]
            scorecard = opt_result["scorecard"]
            base_ch4 = float(methane["niu_eu_animal_c"]["ch4_g_day"])
            ch4_after = (
                additive_result["yeni_ch4_g_day"] if additive_result is not None else base_ch4
            )
            net_red = (
                additive_result["net_ch4_azalma_pct"] if additive_result is not None else 0.0
            )
            add_cost = (
                additive_result["toplam_katki_maliyeti_tl_gun"]
                if additive_result is not None
                else 0.0
            )
            total_head_cost = (
                float(stats["maliyet_tl_gun"]) + float(add_cost)
                if add_cost is not None
                else None
            )

            # Row 1 — 4 equal KPI cards
            k1, k2, k3, k4 = st.columns(4, gap="medium")
            k1.metric(
                "Katkılı CH₄",
                _fmt_metric(ch4_after, ".1f", " g/gün", unavailable=UNAVAILABLE_TEXT),
                delta=(
                    f"-{net_red:.2f}% ({base_ch4:.0f} g bazal)"
                    if net_red is not None
                    else "Belirsiz"
                ),
                delta_color="inverse",
            )
            k2.metric(
                "Yıllık CO₂e Azaltımı",
                _fmt_metric(
                    herd_result["yillik_azaltilan_ton_co2e"] if herd_result else 0.0,
                    ".2f",
                    " ton/yıl",
                    unavailable=UNAVAILABLE_TEXT,
                ),
                delta=f"{herd_size} baş sürü",
                delta_color="off",
            )
            k3.metric(
                "Günlük Maliyet",
                f"₺{total_head_cost:.2f} / baş" if total_head_cost is not None else UNAVAILABLE_TEXT,
                delta=_fmt_metric(stats["maliyet_tl_L_sut"], ".2f", " TL/L yem", unavailable=UNAVAILABLE_TEXT),
                delta_color="off",
            )
            k4.metric(
                "Mikrobiyom Skoru",
                f"{microbiome_result['mikrobiyom_saglik_skoru_0_100']:.1f} / 100",
                delta=(
                    f"SARA: {bolus_summary['risk_seviyesi']}"
                    if bolus_summary is not None
                    else "Bolus yok"
                ),
                delta_color="off",
            )

            _spacer()

            # Row 2 — 2 wide cards: Pareto | Scorecard Donut & Export
            r2_left, r2_right = st.columns([1.65, 1.0], gap="large")
            with r2_left:
                with st.container(border=True):
                    _card_title("Maliyet – Metan Değiş Tokuşu")
                    st.plotly_chart(
                        _make_pareto_figure(
                            pareto_pts,
                            float(stats["maliyet_tl_gun"]),
                            base_ch4,
                            float(alpha),
                            height=360,
                            show_title=False,
                        ),
                        use_container_width=True,
                    )
            with r2_right:
                with st.container(border=True):
                    _card_title("3 Kademeli Skor Kartı & Reçete")
                    hard_items = scorecard["sert_kisitlar"]
                    total_hard = len(hard_items)
                    passed_hard = sum(
                        1 for v in hard_items.values() if v["durum"] in ("Geçti", "Esnetildi")
                    )
                    target_items = scorecard["besleme_hedefleri"]
                    total_targets = len(target_items)
                    opt_targets = sum(
                        1 for v in target_items.values() if v["durum"] == "Optimum"
                    )
                    sara = scorecard["klinik_riskler"]["sara_riski"]
                    cap = scorecard["klinik_riskler"]["ca_p_dengesi"]
                    ood_ok = bool(ml_result["egitim_araligi_icinde"])

                    st.plotly_chart(
                        _make_scorecard_donut(passed_hard, total_hard, height=210),
                        use_container_width=True,
                    )

                    hard_cls = "rm-status-ok" if passed_hard == total_hard else "rm-status-bad"
                    tgt_cls = "rm-status-ok" if opt_targets == total_targets else "rm-status-warn"
                    sara_cls = (
                        "rm-status-ok"
                        if sara["seviye"] == "Düşük"
                        else ("rm-status-warn" if sara["seviye"] == "Orta" else "rm-status-bad")
                    )
                    cap_cls = "rm-status-ok" if cap["durum"] == "Dengeli" else "rm-status-warn"
                    ood_cls = "rm-status-ok" if ood_ok else "rm-status-warn"

                    st.markdown(
                        f"""
                        <div style="margin: 6px 0 14px 0;">
                            <div class="rm-status-row">
                                <span class="rm-status-key">Sert Kısıtlar</span>
                                <span class="{hard_cls}">{passed_hard}/{total_hard} Uygun</span>
                            </div>
                            <div class="rm-status-row">
                                <span class="rm-status-key">Besleme Hedefleri</span>
                                <span class="{tgt_cls}">{opt_targets}/{total_targets} Optimum</span>
                            </div>
                            <div class="rm-status-row">
                                <span class="rm-status-key">Rasyon SARA Ön Tarama</span>
                                <span class="{sara_cls}">{html.escape(str(sara['seviye']))}</span>
                            </div>
                            <div class="rm-status-row">
                                <span class="rm-status-key">Ca:P Mineral Dengesi</span>
                                <span class="{cap_cls}">{cap['ca_p_orani']:.2f} ({html.escape(str(cap['durum']))})</span>
                            </div>
                            <div class="rm-status-row">
                                <span class="rm-status-key">Hibrit ML (OOD)</span>
                                <span class="{ood_cls}">{'Aralık İçinde' if ood_ok else 'OOD Uyarısı'}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    _render_download_pair(
                        profile,
                        opt_result,
                        feeds_df,
                        additive_result,
                        herd_result,
                        microbiome_result,
                        ml_result,
                        mode,
                        key_prefix="home_dl",
                        pdf_label="📄 PDF Reçete İndir",
                        csv_label="📥 CSV İndir",
                    )

            _spacer()

            # Row 3 — 2 wide cards: Tabbed Econ/Microbiome | Clinical & Regulatory Alerts
            r3_left, r3_right = st.columns([1.25, 1.0], gap="large")
            with r3_left:
                with st.container(border=True):
                    _card_title("Sürü Ekonomisi ve Mikrobiyom Özeti")
                    tab_econ, tab_mic = st.tabs(["Sürü Ekonomisi", "Mikrobiyom & SARA (Proxy)"])
                    with tab_econ:
                        if additive_result is not None and herd_result is not None:
                            st.plotly_chart(
                                _make_econ_bar_figure(
                                    additive_result, herd_result, height=260, show_title=False
                                ),
                                use_container_width=True,
                            )
                            net_suru = herd_result.get("gunluk_net_ekonomik_maliyet_suru_tl")
                            cb_price = herd_result.get("net_basabas_karbon_fiyati_tl_ton_co2e")
                            st.markdown(
                                f'<div class="rm-summary-line">'
                                f'<strong>Net Günlük Sürü:</strong> {_fmt_metric(net_suru, ".2f", " TL/gün", UNAVAILABLE_TEXT)} · '
                                f'<strong>Başabaş Karbon:</strong> {_fmt_metric(cb_price, ".0f", " TL/tCO₂e", UNAVAILABLE_TEXT)}'
                                f'</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.info("Katkı veya sürü ekonomisi hesaplanamadı.")
                    with tab_mic:
                        st.plotly_chart(
                            _make_microbiome_bar_figure(microbiome_result, height=260),
                            use_container_width=True,
                        )
                        sara_lbl = (
                            bolus_summary["risk_seviyesi"] if bolus_summary is not None else "Veri yok"
                        )
                        st.markdown(
                            f'<div class="rm-summary-line">'
                            f'<strong>A:P (proxy):</strong> {microbiome_result["tahmini_asetat_propiyonat_orani"]:.2f} · '
                            f'<strong>H₂:</strong> {html.escape(str(microbiome_result["h2_yutak_dengesi"]))} · '
                            f'<strong>Bolus SARA:</strong> {html.escape(str(sara_lbl))}'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
                        st.caption("Mekanistik literatür proxy göstergesidir; 16S rRNA / metagenomik ölçüm değildir.")

            with r3_right:
                with st.container(border=True):
                    _card_title("Klinik & Mevzuat Uyarıları")
                    alerts_rendered = 0

                    # 1) Critical safety/regulatory alerts (e.g. Asparagopsis)
                    if additive_result and additive_result.get("kirmizi_uyarilar"):
                        merged_red = " ".join(str(x) for x in additive_result["kirmizi_uyarilar"][:2])
                        _render_alert_card("Kritik Mevzuat / Güvenlik Uyarısı", merged_red, variant="danger")
                        alerts_rendered += 1

                    # 2) Active additive / TR regulatory status or warning
                    active_names = [
                        d["ad_tr"]
                        for d in (additive_result or {}).get("katki_detaylari", [])
                        if (d.get("uygulanan_doz") or 0) > 0
                    ]
                    if additive_result and additive_result.get("uyarilar"):
                        _render_alert_card(
                            "Aktif Katkı & Doz Notu",
                            str(additive_result["uyarilar"][0]),
                            variant="warning",
                        )
                    else:
                        add_label = ", ".join(active_names) if active_names else "Seçilmedi"
                        mode_note = (
                            "TR ruhsatlı saha kapsamındadır."
                            if mode == "tr_saha"
                            else "Ar-Ge simülasyon modundadır; saha reçetesi değildir."
                        )
                        _render_alert_card(
                            "Katkı & Mevzuat Durumu",
                            f"Aktif katkı: {add_label}. {mode_note}",
                            variant="success" if mode == "tr_saha" else "warning",
                        )
                    alerts_rendered += 1

                    # 3) Clinical SARA & mineral balance
                    sara_bolus = (
                        bolus_summary["risk_seviyesi"] if bolus_summary is not None else "Veri yok"
                    )
                    sara_variant = (
                        "danger"
                        if sara_bolus == "YUKSEK_SARA" or sara["seviye"] == "Yüksek"
                        else ("warning" if sara_bolus == "ORTA" or sara["seviye"] == "Orta" else "success")
                    )
                    _render_alert_card(
                        "Klinik SARA & Mineral Özeti",
                        (
                            f"Rasyon SARA ön tarama: {sara['seviye']} (puan {sara['sara_risk_puani']}). "
                            f"Bolus telemetri: {sara_bolus}. Ca:P oranı {cap['ca_p_orani']:.2f} ({cap['durum']})."
                        ),
                        variant=sara_variant,
                    )
                    alerts_rendered += 1

                    # 4) ML surrogate / OOD notice (keep max 4 cards)
                    if alerts_rendered < 4:
                        ml_variant = "info" if ood_ok else "warning"
                        ood_msg = (
                            "Girdi değerleri eğitim aralığı içindedir."
                            if ood_ok
                            else "Bazı girdiler eğitim aralığı dışındadır (OOD ekstrapolasyon uyarısı)."
                        )
                        _render_alert_card(
                            "Hibrit ML Doğrulama Durumu",
                            f"{ood_msg} Model sentetik fizik-bilgili surrogate olup gerçek çiftlik doğrulaması henüz yapılmamıştır.",
                            variant=ml_variant,
                        )

    # =========================================================================
    # GÖRÜNÜM 2 — Rasyon Optimizasyonu
    # =========================================================================
    elif active_view == "Rasyon Optimizasyonu":
        if not opt_result["feasible"] or opt_result["ration_stats"] is None:
            st.error(opt_result["message"])
            st.subheader("Sıkışan / Uygulanan Kısıt Sınırları")
            bounds_rows = [
                {"Kısıt": k, "Alt Sınır": round(v[0], 3), "Üst Sınır": round(v[1], 3)}
                for k, v in opt_result["applied_bounds"].items()
            ]
            st.dataframe(pd.DataFrame(bounds_rows), use_container_width=True, hide_index=True)
        else:
            stats = opt_result["ration_stats"]
            methane = opt_result["methane"]
            scorecard = opt_result["scorecard"]
            niu_ch4 = float(methane["niu_eu_animal_c"]["ch4_g_day"])

            c1, c2, c3, c4 = st.columns(4, gap="medium")
            c1.metric("Günlük Yem", f"₺{stats['maliyet_tl_gun']:.2f} / baş", delta_color="off")
            c2.metric(
                "Süt Başına",
                _fmt_metric(stats["maliyet_tl_L_sut"], ".2f", " TL/L", unavailable=UNAVAILABLE_TEXT),
                delta_color="off",
            )
            c3.metric("Bazal CH₄", f"{niu_ch4:.1f} g/gün", delta="Niu Eq. 23", delta_color="off")
            c4.metric(
                "Kaba Yem Oranı",
                f"%{stats['kaba_yem_orani_pct']:.1f}",
                delta=f"peNDF>1.18: %{stats['pendf_1_18_pct']:.1f}",
                delta_color="off",
            )

            _spacer()

            with st.container(border=True):
                _card_title("Hammadde TMR Tablosu")
                tmr_df = _build_tmr_dataframe(opt_result, feeds_df)
                st.dataframe(
                    tmr_df.style.format(
                        {
                            "KM (%)": "{:.1f}",
                            "KM (kg/gün)": "{:.3f}",
                            "Yaş (kg/gün)": "{:.3f}",
                            "KM Payı (%)": "{:.1f}",
                            "Fiyat Yaş (TL/kg)": "{:.2f}",
                            "Maliyet (TL/gün)": "{:.2f}",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

            _spacer()

            col_l, col_r = st.columns(2, gap="large")
            with col_l:
                with st.container(border=True):
                    _card_title("TMR Bileşimi (Yaş vs. KM kg)")
                    fig_tmr = go.Figure()
                    fig_tmr.add_trace(
                        go.Bar(
                            name="Yaş (kg/gün)",
                            y=tmr_df["Hammadde"],
                            x=tmr_df["Yaş (kg/gün)"],
                            orientation="h",
                            marker_color=ACCENT_GREEN,
                        )
                    )
                    fig_tmr.add_trace(
                        go.Bar(
                            name="KM (kg/gün)",
                            y=tmr_df["Hammadde"],
                            x=tmr_df["KM (kg/gün)"],
                            orientation="h",
                            marker_color=ACCENT_CYAN,
                        )
                    )
                    fig_tmr.update_layout(barmode="group", yaxis={"autorange": "reversed"})
                    fig_tmr.update_xaxes(title_text="kg / baş / gün")
                    st.plotly_chart(
                        _style_plotly(fig_tmr, title=None, height=370),
                        use_container_width=True,
                    )
            with col_r:
                with st.container(border=True):
                    _card_title("Maliyet – Metan Değiş Tokuşu")
                    st.plotly_chart(
                        _make_pareto_figure(
                            pareto_pts,
                            float(stats["maliyet_tl_gun"]),
                            niu_ch4,
                            float(alpha),
                            height=370,
                            show_title=False,
                        ),
                        use_container_width=True,
                    )

            _spacer()

            with st.container(border=True):
                _card_title(
                    f"3 Kademeli Veteriner Skor Kartı "
                    f"(Uygulanan Güvenlik Payı: %{scorecard['uygulanan_guvenlik_payi_pct']:.1f})"
                )
                sc_tab1, sc_tab2, sc_tab3 = st.tabs(
                    ["1. Sert Kısıtlar", "2. Besleme Hedefleri", "3. Klinik Riskler (Ön Tarama)"]
                )
                with sc_tab1:
                    hard_rows = [
                        {
                            "Kısıt": k,
                            "Değer": round(float(v["deger"]), 3),
                            "Alt Sınır": round(float(v["min"]), 3),
                            "Üst Sınır": round(float(v["maks"]), 3),
                            "Birim": v.get("birim", ""),
                            "Durum": v["durum"],
                        }
                        for k, v in scorecard["sert_kisitlar"].items()
                    ]
                    st.dataframe(pd.DataFrame(hard_rows), use_container_width=True, hide_index=True)
                with sc_tab2:
                    target_rows = [
                        {
                            "Gösterge": k,
                            "Değer": round(float(v["deger"]), 3),
                            "Hedef Min": round(float(v["hedef_min"]), 3),
                            "Hedef Maks": round(float(v["hedef_maks"]), 3),
                            "Birim": v.get("birim", ""),
                            "Durum": v["durum"],
                        }
                        for k, v in scorecard["besleme_hedefleri"].items()
                    ]
                    st.dataframe(pd.DataFrame(target_rows), use_container_width=True, hide_index=True)
                with sc_tab3:
                    sara = scorecard["klinik_riskler"]["sara_riski"]
                    cap = scorecard["klinik_riskler"]["ca_p_dengesi"]
                    ck1, ck2 = st.columns(2, gap="large")
                    with ck1:
                        st.metric(
                            "SARA Risk Seviyesi",
                            sara["seviye"],
                            delta=f"Puan: {sara['sara_risk_puani']}",
                            delta_color="off",
                        )
                        if sara["tetikleyiciler"]:
                            for trg in sara["tetikleyiciler"]:
                                st.write(f"• {trg}")
                        else:
                            st.write("• Rasyon temelli SARA tetikleyicisi saptanmadı.")
                    with ck2:
                        st.metric(
                            "Ca:P Dengesi",
                            cap["durum"],
                            delta=f"Oran: {cap['ca_p_orani']:.2f}",
                            delta_color="off",
                        )
                        for cw in cap["uyarilar"]:
                            st.warning(cw)

            _spacer(small=True)
            with st.expander("Bilimsel Notlar ve Metodoloji", expanded=False):
                st.write(
                    "- **Optimizasyon Motoru:** `scipy.optimize.linprog` (HiGHS) ile `alpha=0.0` "
                    "minimum yem maliyeti, `alpha=1.0` minimum bazal enterik metan (Niu Eq. 23 doğrusal yaklaşımı) "
                    "arasında ağırlıklı Pareto çözümü üretilir."
                )
                st.write(
                    "- **Güvenlik Payı:** Pozitif `%` değeri `NEL`, `ME`, `DMI` ve `HP` alt sınırlarını artırır, "
                    "nişasta üst sınırını daraltarak sınırda çalışmayı önler; skor kartı aynı dinamik sınırları kullanır."
                )
                st.write(
                    "- **peNDF Notu:** `peNDF > 1.18 mm` ve `peNDF > 8 mm` değerleri Feedipedia / Mertens / Zebeli "
                    "katsayılarından tahmin edilir; doğrudan Penn State Elek (PSPS) saha ölçümü değildir."
                )

    # =========================================================================
    # GÖRÜNÜM 3 — Doğal Katkılar & Ekonomi
    # =========================================================================
    elif active_view == "Doğal Katkılar & Ekonomi":
        if not opt_result["feasible"] or opt_result["ration_stats"] is None:
            _render_infeasible_notice(opt_result, "Doğal Katkı ve Sürü Ekonomisi modülü")
        elif additive_selection_error:
            st.warning(additive_selection_error)
        elif additive_compute_error:
            st.error(additive_compute_error)
        elif additive_result is not None and herd_result is not None:
            base_ch4 = float(opt_result["methane"]["niu_eu_animal_c"]["ch4_g_day"])
            m1, m2, m3, m4 = st.columns(4, gap="medium")
            m1.metric(
                "Katkılı CH₄",
                _fmt_metric(additive_result["yeni_ch4_g_day"], ".1f", " g/gün", unavailable=UNAVAILABLE_TEXT),
                delta=(
                    f"-{additive_result['net_ch4_azalma_pct']:.2f}%"
                    if additive_result["net_ch4_azalma_pct"] is not None
                    else "Belirsiz"
                ),
                delta_color="inverse",
            )
            m2.metric(
                "Yıllık CO₂e",
                _fmt_metric(herd_result["yillik_azaltilan_ton_co2e"], ".2f", " ton/yıl", unavailable=UNAVAILABLE_TEXT),
                delta=f"{herd_size} baş",
                delta_color="off",
            )
            m3.metric(
                "Katkı Maliyeti",
                _fmt_metric(additive_result["toplam_katki_maliyeti_tl_gun"], ".2f", " TL/baş", unavailable=UNAVAILABLE_TEXT),
                delta_color="off",
            )
            m4.metric(
                "Başabaş Karbon",
                _fmt_metric(
                    herd_result["net_basabas_karbon_fiyati_tl_ton_co2e"],
                    ".0f",
                    " TL/tCO₂e",
                    unavailable=UNAVAILABLE_TEXT,
                ),
                delta_color="off",
            )

            _spacer(small=True)

            e1, e2, e3 = st.columns(3, gap="medium")
            e1.metric(
                "Süt Gelir Etkisi",
                _fmt_metric(
                    -float(herd_result["gunluk_sut_gelir_kaybi_bas_tl"]),
                    "+.2f",
                    " TL/baş",
                    unavailable=UNAVAILABLE_TEXT,
                ),
                delta_color="off",
            )
            e2.metric(
                "DMI Yem Etkisi",
                _fmt_metric(
                    herd_result["gunluk_dmi_yem_etkisi_bas_tl"],
                    "+.2f",
                    " TL/baş",
                    unavailable=UNAVAILABLE_TEXT,
                ),
                delta_color="off",
            )
            e3.metric(
                "Net Sürü Etkisi",
                _fmt_metric(
                    herd_result["gunluk_net_ekonomik_maliyet_suru_tl"],
                    ".2f",
                    " TL/sürü",
                    unavailable=UNAVAILABLE_TEXT,
                ),
                delta_color="off",
            )

            _spacer()

            g_left, g_right = st.columns(2, gap="large")
            with g_left:
                with st.container(border=True):
                    _card_title("Bazal vs. Katkılı Günlük Enterik Metan")
                    ch4_after_val = (
                        float(additive_result["yeni_ch4_g_day"])
                        if additive_result["yeni_ch4_g_day"] is not None
                        else 0.0
                    )
                    fig_ch4 = go.Figure(
                        data=[
                            go.Bar(
                                x=["Bazal Rasyon", "Katkılı Senaryo"],
                                y=[base_ch4, ch4_after_val],
                                marker_color=["#475569", ACCENT_GREEN],
                                text=[f"{base_ch4:.1f}", f"{ch4_after_val:.1f}"],
                                textposition="outside",
                                cliponaxis=False,
                            )
                        ]
                    )
                    fig_ch4.update_yaxes(title_text="g CH₄ / gün")
                    st.plotly_chart(
                        _style_plotly(fig_ch4, title=None, height=360),
                        use_container_width=True,
                    )
            with g_right:
                with st.container(border=True):
                    _card_title("Günlük Ekonomik Bileşenler (+ Maliyet / - Kazanç)")
                    st.plotly_chart(
                        _make_econ_bar_figure(additive_result, herd_result, height=360, show_title=False),
                        use_container_width=True,
                    )

            for kw in additive_result["kirmizi_uyarilar"]:
                st.error(kw)

            critical_warn_keys = ("ölçekleme yapılmadı", "eksik", "deneysel yüksek doz", "bilinmiyor")
            for uw in additive_result["uyarilar"]:
                if any(k in uw.lower() for k in critical_warn_keys):
                    st.warning(uw)
            for hw in herd_result.get("uyarilar", []):
                if any(k in hw.lower() for k in critical_warn_keys):
                    st.info(hw)

            _spacer(small=True)
            with st.expander("Bilimsel Notlar ve Metodoloji", expanded=False):
                st.write(
                    "- **Çoklu Katkı Kuralı (Hristov vd. 2025):** Aynı anda en fazla 2 farklı ana gruptan katkı seçilebilir; "
                    "birleşik etki `1 - ∏(1 - rᵢ)` çarpımsal alt-toplamsal formülüyle hesaplanır."
                )
                st.write(
                    "- **Doz–Yanıt Şeffaflığı:** Meta-analiz alt-orta-üst bandı üzerinden yapılan parçalı doğrusal "
                    "interpolasyonlar senaryo yaklaşımıdır; tekil klinik doz-cevap eğrisi yerine geçmez."
                )
                for uw in additive_result["uyarilar"]:
                    st.caption(f"• {uw}")
                for hw in herd_result.get("uyarilar", []):
                    st.caption(f"• {hw}")

    # =========================================================================
    # GÖRÜNÜM 4 — Mikrobiyom & Canlı Bolus
    # =========================================================================
    elif active_view == "Mikrobiyom & Canlı Bolus":
        if bolus_error:
            st.error(bolus_error)
        elif bolus_summary is not None and anomaly_res is not None:
            risk_badge = {
                "DUSUK": "🟢 DÜŞÜK",
                "ORTA": "🟡 ORTA",
                "YUKSEK_SARA": "🔴 YÜKSEK SARA",
            }[bolus_summary["risk_seviyesi"]]
            if bolus_summary["risk_seviyesi"] == "YUKSEK_SARA":
                st.error(
                    "Yüksek SARA riski saptandı! Bolus pH eşikleri aşıldı; rasyon peNDF ve nişasta düzeyini "
                    "ve yemleme yönetimini veteriner hekimle acilen değerlendiriniz."
                )

            k1, k2, k3, k4 = st.columns(4, gap="medium")
            k1.metric("SARA Riski", risk_badge, delta_color="off")
            k2.metric(
                "Plaizier (<5.6)",
                f"{bolus_summary['ph_istatistikleri']['ph_5_6_alti_dk']:.0f} dk",
                delta="Uygulanabilir" if bolus_summary["plaizier_2008_uygulanabilir"] else "Retikülerde pasif",
                delta_color="off",
            )
            k3.metric(
                "Zebeli (<5.8 / <6.0)",
                f"{bolus_summary['ph_istatistikleri']['ph_5_8_alti_dk']:.0f} / "
                f"{bolus_summary['ph_istatistikleri']['ph_6_0_alti_dk']:.0f} dk",
                delta_color="off",
            )
            if bolus_summary["sicaklik_istatistikleri"] is not None:
                ts = bolus_summary["sicaklik_istatistikleri"]
                k4.metric(
                    "Sıcaklık & Su İçme",
                    f"{ts['ortalama_fizyolojik_c']:.2f} °C",
                    delta=(
                        f"{ts['su_icme_olayi_sayisi']} su içme · "
                        + ("Ateş/Isı Stresi!" if ts["isi_stresi_veya_ates_uyarisi"] else "Normal")
                    ),
                    delta_color="off",
                )
            else:
                k4.metric(
                    "Anomali Sayısı",
                    f"{anomaly_res['anomali_sayisi']}",
                    delta="Sıcaklık verisi yok",
                    delta_color="off",
                )

            _spacer()

            with st.container(border=True):
                _card_title(
                    f"24 Saatlik Bolus Telemetrisi & Anomali Tespiti ({anomaly_res['anomali_sayisi']} nokta)"
                )
                t_hr = [t / 60.0 for t in time_min]
                anom_idx = anomaly_res["anomali_indeksleri"]
                fig_bolus = make_subplots(specs=[[{"secondary_y": temp_series is not None}]])
                fig_bolus.add_trace(
                    go.Scatter(
                        x=t_hr,
                        y=ph_series,
                        mode="lines",
                        name=f"pH ({data_source_label})",
                        line=dict(color=ACCENT_CYAN, width=2.2),
                    ),
                    secondary_y=False,
                )
                if anom_idx:
                    fig_bolus.add_trace(
                        go.Scatter(
                            x=[t_hr[i] for i in anom_idx],
                            y=[ph_series[i] for i in anom_idx],
                            mode="markers",
                            name="Anomaliler",
                            marker=dict(color=ACCENT_RED, size=8, symbol="x"),
                        ),
                        secondary_y=False,
                    )
                for thresh, color, label in (
                    (5.6, ACCENT_RED, "5.6 Plaizier"),
                    (5.8, ACCENT_AMBER, "5.8 Zebeli (Rumen)"),
                    (6.0, ACCENT_GREEN, "6.0 Zebeli (Retiküler)"),
                ):
                    fig_bolus.add_hline(
                        y=thresh,
                        line_dash="dash",
                        line_color=color,
                        annotation_text=label,
                        secondary_y=False,
                    )
                if temp_series is not None:
                    fig_bolus.add_trace(
                        go.Scatter(
                            x=t_hr,
                            y=temp_series,
                            mode="lines",
                            name="Sıcaklık (°C)",
                            line=dict(color="#FB923C", width=1.4),
                            opacity=0.72,
                        ),
                        secondary_y=True,
                    )
                    fig_bolus.update_yaxes(title_text="Sıcaklık (°C)", secondary_y=True)
                fig_bolus.update_yaxes(title_text="pH", secondary_y=False)
                fig_bolus.update_xaxes(title_text="Saat")
                st.plotly_chart(
                    _style_plotly(fig_bolus, title=None, height=390),
                    use_container_width=True,
                )

        _spacer()

        st.markdown(
            """
            <div class="rm-callout">
                <strong>🔬 Mekanistik Literatür Proxy — 16S rRNA / Metagenomik Laboratuvar Ölçümü Değildir.</strong>
                Aşağıdaki skorlar rasyon kimyası, katkı mekanizmaları ve bolus pH verisinden türetilen
                literatür bazlı göstergelerdir.
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not opt_result["feasible"] or microbiome_result is None:
            _render_infeasible_notice(opt_result, "Mikrobiyom Modülasyon Paneli")
        else:
            fg = microbiome_result["fonksiyonel_gruplar"]
            mc1, mc2, mc3 = st.columns(3, gap="medium")
            mc1.metric(
                "Mikrobiyom Skoru",
                f"{microbiome_result['mikrobiyom_saglik_skoru_0_100']:.1f} / 100",
                delta_color="off",
            )
            mc2.metric(
                "A:P Oranı (Proxy)",
                f"{microbiome_result['tahmini_asetat_propiyonat_orani']:.2f}",
                delta_color="off",
            )
            mc3.metric("H₂ Yutak Dengesi", microbiome_result["h2_yutak_dengesi"], delta_color="off")

            _spacer()

            grp_labels = [
                "Metanojenik Arkeler",
                "Selülolitik Bakteriler",
                "Laktat Kullan. & Propiyonat",
                "Protozoa & Proteoliz",
            ]
            grp_keys = [
                "metanojenik_arkeler",
                "selulolitik_bakteriler",
                "laktat_kullanicilari_ve_propiyonat",
                "protozoa_ve_proteoliz_dengesi",
            ]
            grp_scores = [float(fg[k]["skor"]) for k in grp_keys]
            r_col, d_col = st.columns([1.05, 1.0], gap="large")
            with r_col:
                with st.container(border=True):
                    _card_title("4 Fonksiyonel Rumen Grubu (Proxy, 0–100)")
                    fig_mic = go.Figure(
                        data=go.Scatterpolar(
                            r=grp_scores + [grp_scores[0]],
                            theta=grp_labels + [grp_labels[0]],
                            fill="toself",
                            line_color=ACCENT_GREEN,
                            fillcolor="rgba(34, 197, 94, 0.22)",
                        )
                    )
                    fig_mic.update_layout(
                        polar=dict(
                            bgcolor="rgba(0,0,0,0)",
                            radialaxis=dict(
                                visible=True,
                                range=[0, 100],
                                gridcolor="rgba(148,163,184,0.18)",
                            ),
                            angularaxis=dict(gridcolor="rgba(148,163,184,0.18)"),
                        )
                    )
                    st.plotly_chart(
                        _style_plotly(fig_mic, title=None, height=360),
                        use_container_width=True,
                    )
            with d_col:
                with st.container(border=True):
                    _card_title("Mekanizma Detayları")
                    for lbl, key in zip(grp_labels, grp_keys):
                        score_val = float(fg[key]["skor"])
                        variant = (
                            "success"
                            if score_val >= 65
                            else ("info" if score_val >= 45 else "warning")
                        )
                        _render_alert_card(
                            f"{lbl} — {score_val:.1f}/100 ({fg[key]['yon']})",
                            str(fg[key]["mekanizma_notu"]),
                            variant=variant,
                        )

            _spacer(small=True)
            with st.expander("Bilimsel Notlar ve Metodoloji", expanded=False):
                if bolus_summary is not None:
                    for bw in bolus_summary["uyarilar"]:
                        st.write(f"- **Bolus:** {bw}")
                    for act in bolus_summary["klinik_aksiyon_onerileri"]:
                        st.caption(f"• {act}")
                for vy in microbiome_result["veteriner_yorumlar"]:
                    st.caption(f"• {vy}")

    # =========================================================================
    # GÖRÜNÜM 5 — Hibrit ML & Reçete
    # =========================================================================
    elif active_view == "Hibrit ML & Reçete":
        if not opt_result["feasible"] or opt_result["ration_stats"] is None or ml_result is None:
            _render_infeasible_notice(opt_result, "Hibrit ML ve Reçete Dışa Aktarım modülü")
        else:
            methane = opt_result["methane"]
            iv = ml_result["tahmin_araligi_80_pct"]
            mm = ml_result["model_metrikleri"]

            ml1, ml2, ml3, ml4 = st.columns(4, gap="medium")
            ml1.metric("Hibrit ML Tahmini", f"{ml_result['ml_ch4_g_gun']:.1f} g/gün", delta_color="off")
            ml2.metric("%80 Kalibre Aralık", f"{iv['alt_g_gun']:.1f} – {iv['ust_g_gun']:.1f} g", delta_color="off")
            ml3.metric(
                "Eğitim Aralığı",
                "🟢 Aralık İçinde" if ml_result["egitim_araligi_icinde"] else "🟠 OOD Uyarısı",
                delta_color="off",
            )
            ml4.metric(
                "Gerçek Veri Onayı",
                "Hayır" if not ml_result["gercek_veri_dogrulamasi_yapildi"] else "Evet",
                delta="Surrogate Model" if not ml_result["gercek_veri_dogrulamasi_yapildi"] else "Doğrulandı",
                delta_color="off",
            )

            for mw in ml_result["uyarilar"]:
                st.warning(mw)

            _spacer()

            with st.container(border=True):
                _card_title("4 Model Enterik CH₄ Karşılaştırması")
                st.plotly_chart(
                    _make_model_comparison_figure(methane, ml_result, height=380, show_title=False),
                    use_container_width=True,
                )

            _spacer()

            ml_l, ml_r = st.columns([1.25, 1.0], gap="large")
            with ml_l:
                with st.container(border=True):
                    _card_title("Hibrit ML Özellik Önemi")
                    imp_df = pd.DataFrame(
                        list(ml_result["ozellik_onemleri"].items()),
                        columns=["Özellik", "Önem"],
                    )
                    fig_imp = go.Figure(
                        data=[
                            go.Bar(
                                x=imp_df["Önem"],
                                y=imp_df["Özellik"],
                                orientation="h",
                                marker_color=ACCENT_CYAN,
                            )
                        ]
                    )
                    fig_imp.update_layout(yaxis={"autorange": "reversed"})
                    fig_imp.update_xaxes(title_text="Göreli Önem")
                    st.plotly_chart(
                        _style_plotly(fig_imp, title=None, height=360),
                        use_container_width=True,
                    )
            with ml_r:
                with st.container(border=True):
                    _card_title("Model Metrikleri & Reçete Çıktısı")
                    st.markdown(
                        f"""
                        <div style="margin-bottom: 18px;">
                            <div class="rm-status-row">
                                <span class="rm-status-key">R² (Holdout Test)</span>
                                <span class="rm-status-ok">{mm['r2']:.3f}</span>
                            </div>
                            <div class="rm-status-row">
                                <span class="rm-status-key">MAE</span>
                                <span>{mm['mae_g_day']:.2f} g/gün</span>
                            </div>
                            <div class="rm-status-row">
                                <span class="rm-status-key">RMSE</span>
                                <span>{mm['rmse_g_day']:.2f} g/gün</span>
                            </div>
                            <div class="rm-status-row">
                                <span class="rm-status-key">RMSPE</span>
                                <span>%{mm['rmspe_pct']:.2f}</span>
                            </div>
                            <div class="rm-status-row">
                                <span class="rm-status-key">%80 Conformal Kapsama</span>
                                <span class="rm-status-ok">%{mm['kapsama_orani_80_pct']*100:.1f}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                    _render_download_pair(
                        profile,
                        opt_result,
                        feeds_df,
                        additive_result,
                        herd_result,
                        microbiome_result,
                        ml_result,
                        mode,
                        key_prefix="export_dl",
                        pdf_label="📄 PDF Reçete İndir",
                        csv_label="📥 CSV İndir",
                    )

            _spacer(small=True)
            with st.expander("Bilimsel Notlar ve Metodoloji", expanded=False):
                st.write(f"- **Veri Kaynağı:** {ml_result['veri_kaynagi_notu']}")
                ipcc = methane["ipcc_2019_tier2"]
                nasem = methane["nasem_2021_eq14_1a"]
                niu = methane["niu_eu_animal_c"]
                st.write(
                    f"- **Niu (2018) Eq. 23:** {niu['ch4_g_day']:.1f} g/gün "
                    f"(RMSPE tahmin bandı: ±%{niu.get('rmspe_pct', 14.6):.1f})."
                )
                st.write(
                    f"- **IPCC (2019) Tier 2:** Seçilen `Ym = %{ipcc['ym_pct']:.1f}` "
                    f"(`GEI = {opt_result['ration_stats']['gei_mj']:.1f} MJ/gün`, "
                    f"tahmini `DE/GE = %{opt_result['ration_stats']['de_ge_est_pct']:.1f}`)."
                )
                st.write(
                    f"- **NASEM (2021) Eq. 14-1a:** {nasem['ch4_g_day']:.1f} g/gün "
                    "(`FA = max(0, EE - 1.0)` tahmini ve `%50` NDF sindirilebilirliği varsayımı)."
                )

    _render_footer()


if __name__ == "__main__":
    main()

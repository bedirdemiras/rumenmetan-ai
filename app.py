"""RumenMetan AI v2.4.1 — Minimalist Koyu Biotech SaaS Karar Destek Arayüzü."""

from __future__ import annotations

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

APP_VERSION = "v2.4.1"
UNAVAILABLE_TEXT = "Hesaplanamaz (veri/maliyet eksik)"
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

# Palette tokens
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
            padding-top: 1.25rem;
            padding-bottom: 2rem;
            max-width: 1440px;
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
            padding: 1rem 1.25rem;
            margin-bottom: 1rem;
        }}
        .rm-hero-title {{
            margin: 0;
            font-size: 1.45rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: {TEXT_PRIMARY};
        }}
        .rm-hero-sub {{
            margin: 0.2rem 0 0 0;
            font-size: 0.86rem;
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
        div[data-testid="stMetric"] {{
            background: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 12px;
            padding: 0.72rem 0.85rem;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.18);
            overflow: visible;
        }}
        div[data-testid="stMetricLabel"],
        div[data-testid="stMetricLabel"] > div,
        div[data-testid="stMetricLabel"] p {{
            color: {TEXT_MUTED};
            font-size: 0.78rem !important;
            line-height: 1.25 !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }}
        div[data-testid="stMetricValue"] {{
            font-size: clamp(1.12rem, 1.48vw, 1.48rem) !important;
            line-height: 1.25 !important;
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
            font-size: 0.75rem !important;
            white-space: normal !important;
            overflow: visible !important;
            text-overflow: unset !important;
        }}
        .rm-brand {{
            font-size: 1.22rem;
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
        .rm-callout {{
            background: {BG_SURFACE};
            border: 1px solid {BORDER_SUBTLE};
            border-left: 3px solid {ACCENT_CYAN};
            border-radius: 10px;
            padding: 0.75rem 0.95rem;
            margin-bottom: 0.8rem;
            font-size: 0.86rem;
            color: #CBD5E1;
        }}
        .rm-callout-danger {{
            border-left-color: {ACCENT_RED};
            background: rgba(239, 68, 68, 0.09);
            border-color: rgba(239, 68, 68, 0.32);
            color: #FECACA;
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
            transition: border-color 150ms ease, background 150ms ease;
        }}
        .stButton > button:hover, .stDownloadButton > button:hover {{
            border-color: rgba(34, 197, 94, 0.6);
            background: rgba(34, 197, 94, 0.12);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _style_plotly(fig: go.Figure, title: str, height: int = 350) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        title=dict(text=title, font=dict(size=14, color=TEXT_PRIMARY), x=0.02, y=0.96, yanchor="top"),
        paper_bgcolor=BG_SURFACE,
        plot_bgcolor=BG_SURFACE,
        font=dict(color="#E2E8F0", size=12),
        height=height,
        margin=dict(l=48, r=20, t=68, b=48),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
        ),
    )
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


def _fmt_metric(val: float | None, fmt: str = ".2f", suffix: str = "") -> str:
    if val is None:
        return UNAVAILABLE_TEXT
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
    mode_text = "TR Ruhsatlı Saha Modu" if mode == "tr_saha" else "Ar-Ge Simülasyon Modu"
    st.markdown(
        f"""
        <div class="rm-hero">
            <div>
                <h1 class="rm-hero-title">{active_view}</h1>
                <p class="rm-hero-sub">
                    RumenMetan AI · {APP_VERSION} — Rumen Mikrobiyomu Modülasyonu &amp; Metan Azaltma Karar Destek Platformu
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
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            label="📥 CSV Rasyon Tablosu İndir (.csv)",
            data=csv_bytes,
            file_name=f"rumenmetan_rasyon_{mode}.csv",
            mime="text/csv",
            use_container_width=True,
            key=f"{key_prefix}_csv",
        )
    with d2:
        st.download_button(
            label="📄 Veteriner Rasyon Reçetesi İndir (.pdf)",
            data=pdf_bytes,
            file_name=f"rumenmetan_recete_{mode}.pdf",
            mime="application/pdf",
            use_container_width=True,
            key=f"{key_prefix}_pdf",
        )


def _make_pareto_figure(
    pareto_pts: list[dict[str, Any]],
    current_cost: float,
    current_ch4: float,
    alpha: float,
    height: int = 350,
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
                ax, ay, xanchor, yanchor = 0, -22, "center", "bottom"
            elif idx == 0:
                ax, ay, xanchor, yanchor = 14, -10, "left", "bottom"
            elif idx == n_cl - 1:
                ax, ay, xanchor, yanchor = -8, -16, "right", "bottom"
            elif idx % 2 == 1:
                ax, ay, xanchor, yanchor = 14, -14, "left", "bottom"
            else:
                ax, ay, xanchor, yanchor = -14, 16, "right", "top"
            fig.add_annotation(
                x=cl["x"],
                y=cl["y"],
                text=lbl_text,
                showarrow=False,
                ax=ax,
                ay=ay,
                xshift=ax,
                yshift=-ay,
                xanchor=xanchor,
                yanchor=yanchor,
                font=dict(size=11, color="#E2E8F0"),
                bgcolor="rgba(14, 21, 37, 0.72)",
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
    fig = _style_plotly(fig, "Maliyet – Bazal Metan Değiş Tokuş Eğrisi (Pareto)", height=height)
    fig.update_layout(
        title=dict(y=0.97, yanchor="top"),
        margin=dict(l=54, r=24, t=78, b=52),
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


def _make_model_comparison_figure(
    methane: dict[str, Any],
    ml_result: dict[str, Any],
    additive_result: dict[str, Any] | None = None,
    height: int = 350,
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
    title = (
        "Model Karşılaştırması & Katkılı CH₄ Senaryosu"
        if additive_result is not None
        else "4 Model Enterik CH₄ Karşılaştırması"
    )
    fig = _style_plotly(fig, title, height=height)
    fig.update_layout(margin=dict(l=54, r=18, t=58, b=66), showlegend=False)
    return fig


def main() -> None:
    _inject_biotech_css()
    _init_session_state()

    feeds_df = cached_load_feeds()
    additives_data = cached_load_additives()
    constraints = cached_load_constraints()
    selectable_additives = get_selectable_additives(additives_data)

    # Sidebar — 5-view navigation & grouped parameters
    with st.sidebar:
        st.markdown(
            f'<div class="rm-brand">🐄 RumenMetan <span class="rm-brand-accent">AI</span></div>'
            f'<div style="color:{TEXT_MUTED};font-size:0.78rem;margin-bottom:0.65rem;">'
            f'Koyu Biotech SaaS · {APP_VERSION}</div>',
            unsafe_allow_html=True,
        )
        mode = st.radio(
            "Çalışma Modu",
            options=["tr_saha", "arge_simulasyon"],
            format_func=lambda m: (
                "TR Ruhsatlı Saha Modu" if m == "tr_saha" else "Ar-Ge Simülasyon Modu"
            ),
            key="work_mode",
        )

        st.markdown('<div class="rm-section-label">Görünümler</div>', unsafe_allow_html=True)
        active_view = st.radio(
            "Navigasyon",
            options=list(NAV_VIEWS),
            label_visibility="collapsed",
            key="active_view",
        )

        st.markdown('<div class="rm-section-label">Hızlı Senaryolar</div>', unsafe_allow_html=True)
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

        with st.expander("Hayvan & Çiftlik Parametreleri", expanded=True):
            bw_kg = st.slider("Canlı Ağırlık (kg)", 520.0, 780.0, step=5.0, key="bw_kg")
            milk_L = st.slider("Günlük Süt Verimi (L/gün)", 15.0, 50.0, step=0.5, key="milk_L")
            milk_fat_pct = st.slider("Süt Yağı (%)", 3.0, 4.8, step=0.05, key="milk_fat_pct")
            milk_protein_pct = st.slider("Süt Proteini (%)", 2.8, 4.0, step=0.05, key="milk_protein_pct")
            dim = st.slider("Laktasyon Günü (DIM)", 1, 305, step=1, key="dim")
            herd_size = st.slider("Sürü Büyüklüğü (baş)", 10, 1000, step=10, key="herd_size")
            milk_price_tl_L = st.number_input(
                "Çiğ Süt Satış Fiyatı (TL/L)",
                min_value=1.0,
                max_value=100.0,
                step=0.5,
                key="milk_price_tl_L",
            )

        with st.expander("Optimizasyon Ayarları", expanded=True):
            safety_margin_pct = st.slider(
                "Güvenlik Payı (%)",
                0.0,
                5.0,
                step=0.5,
                key="safety_margin_pct",
                help="NEL, ME, DMI ve HP alt sınırlarını artırır; nişasta üst sınırını daraltır.",
            )
            alpha = st.slider(
                "Maliyet (0) ↔ Metan (1)",
                0.0,
                1.0,
                step=0.05,
                key="alpha",
            )

    # Sanitize additive state before any widgets or calculations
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

    # Interactive controls positioned inside view 2 and view 3 before live downstream compute
    uploaded_bolus_error: str | None = None
    data_source_label = "Sentetik Demo Telemetri"
    bolus_data = generate_synthetic_bolus_day(scenario=st.session_state["bolus_scenario"], seed=42)
    ph_series: list[float] = bolus_data["ph_serisi"]
    temp_series: list[float] | None = bolus_data["sicaklik_c_serisi"]
    time_min: list[float] = bolus_data["zaman_dk"]
    sample_interval = float(bolus_data["orneklem_araligi_dk"])

    if active_view == "Mikrobiyom & Canlı Bolus":
        b1, b2, b3 = st.columns([1.0, 1.0, 1.2])
        with b1:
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
        with b2:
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
        with b3:
            uploaded_csv = st.file_uploader(
                "Opsiyonel Bolus CSV ('ph' zorunlu, 'temp_c' opsiyonel)",
                type=["csv"],
            )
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
    if active_view == "Doğal Katkılar & Ekonomi" and opt_result["feasible"] and opt_result["ration_stats"] is not None:
        if mode == "tr_saha":
            st.markdown(
                """
                <div class="rm-callout">
                    <strong>Mevzuat Filtresi:</strong> Asparagopsis spp. (kırmızı deniz yosunu)
                    Türkiye/AB/ABD süt sığırı ruhsatına sahip olmadığından TR Ruhsatlı Saha Modunda
                    seçilemez. İncelemek için sol panelden <strong>Ar-Ge Simülasyon Modu</strong>'na geçiniz.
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
            st.markdown('<div class="rm-section-label">Doz &amp; Ürün Ayarları</div>', unsafe_allow_html=True)
            dose_cols = st.columns(len(selected_raw))
            for col, aid in zip(dose_cols, selected_raw):
                with col:
                    info = selectable_additives[aid]
                    st.markdown(f"**{info['ad_tr']}**")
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
                            st.warning("30.0 g CT/kg KM üzerindeki doz deneysel yüksek doz simülasyonudur.")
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
                        _clamp_state_value("dose_cok_suslu_bakteriyel_probiyotikler_dfm_b", 0.0, 50.0)
                        st.slider(
                            "DFM Dozu (×10⁹ CFU / baş / gün)",
                            min_value=0.0,
                            max_value=50.0,
                            step=0.5,
                            key="dose_cok_suslu_bakteriyel_probiyotikler_dfm_b",
                        )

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
    # GÖRÜNÜM 1 — Ana Panel (Yönetici & Klinik Özet)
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

            k1, k2, k3, k4 = st.columns(4)
            k1.metric(
                "Günlük CH₄ (Katkılı)",
                _fmt_metric(ch4_after, ".1f", " g/gün"),
                delta=f"-{net_red:.2f}% ({base_ch4:.0f} g bazal)" if net_red is not None else "Belirsiz",
                delta_color="inverse",
            )
            k2.metric(
                "Yıllık Sürü CO₂e Azaltımı",
                _fmt_metric(
                    herd_result["yillik_azaltilan_ton_co2e"] if herd_result else 0.0,
                    ".2f",
                    " ton/yıl",
                ),
                delta=f"{herd_size} baş sürü",
                delta_color="off",
            )
            k3.metric(
                "Günlük Yem + Katkı Maliyeti",
                f"₺{total_head_cost:.2f} / baş" if total_head_cost is not None else UNAVAILABLE_TEXT,
                delta=_fmt_metric(stats["maliyet_tl_L_sut"], ".2f", " TL/L yem"),
                delta_color="off",
            )
            k4.metric(
                "Mikrobiyom Sağlık Skoru",
                f"{microbiome_result['mikrobiyom_saglik_skoru_0_100']:.1f} / 100",
                delta=(
                    f"SARA: {bolus_summary['risk_seviyesi']}"
                    if bolus_summary is not None
                    else "Bolus yok"
                ),
                delta_color="off",
            )

            g1, g2 = st.columns([1.08, 1.0])
            with g1:
                st.plotly_chart(
                    _make_model_comparison_figure(methane, ml_result, additive_result, height=375),
                    use_container_width=True,
                )
            with g2:
                st.plotly_chart(
                    _make_pareto_figure(
                        pareto_pts, float(stats["maliyet_tl_gun"]), base_ch4, float(alpha), height=375
                    ),
                    use_container_width=True,
                )

            b_left, b_right = st.columns([1.35, 1.0])
            with b_left:
                st.markdown('<div class="rm-section-label">Optimize TMR Özeti</div>', unsafe_allow_html=True)
                tmr_df = _build_tmr_dataframe(opt_result, feeds_df)
                st.dataframe(
                    tmr_df[["Hammadde", "KM (kg/gün)", "Yaş (kg/gün)", "KM Payı (%)", "Maliyet (TL/gün)"]].style.format(
                        {
                            "KM (kg/gün)": "{:.3f}",
                            "Yaş (kg/gün)": "{:.3f}",
                            "KM Payı (%)": "{:.1f}",
                            "Maliyet (TL/gün)": "{:.2f}",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                    height=265,
                )
            with b_right:
                st.markdown('<div class="rm-section-label">Klinik &amp; Mevzuat Özeti</div>', unsafe_allow_html=True)
                sc_ok = bool(scorecard["tum_sert_kisitlar_gecti"])
                ood_ok = bool(ml_result["egitim_araligi_icinde"])
                sara_level = (
                    bolus_summary["risk_seviyesi"] if bolus_summary is not None else "VERİ YOK"
                )
                st.markdown(
                    f"""
                    <div class="rm-badges" style="margin-bottom:0.75rem;">
                        <span class="rm-badge {'rm-badge-green' if sc_ok else 'rm-badge-red'}">
                            Skor Kartı: {'TÜMÜ GEÇTİ' if sc_ok else 'İHLAL VAR'}
                        </span>
                        <span class="rm-badge {'rm-badge-green' if ood_ok else 'rm-badge-amber'}">
                            ML: {'Aralık İçinde' if ood_ok else 'OOD Uyarısı'}
                        </span>
                        <span class="rm-badge {'rm-badge-green' if sara_level == 'DUSUK' else ('rm-badge-amber' if sara_level == 'ORTA' else 'rm-badge-red')}">
                            Bolus SARA: {sara_level}
                        </span>
                    </div>
                    <div class="rm-callout">
                        <strong>Aktif Katkılar:</strong>
                        {', '.join(d['ad_tr'] for d in (additive_result or {}).get('katki_detaylari', [])) or 'Seçilmedi'}<br/>
                        <strong>A:P Oranı (proxy):</strong> {microbiome_result['tahmini_asetat_propiyonat_orani']:.2f} ·
                        <strong>H₂ Dengesi:</strong> {microbiome_result['h2_yutak_dengesi']}<br/>
                        <strong>Gerçek Veri ML Doğrulaması:</strong> Hayır (fizik-bilgili surrogate)
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if additive_result:
                    for kw in additive_result["kirmizi_uyarilar"]:
                        st.error(kw)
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

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Günlük Yem Maliyeti", f"{stats['maliyet_tl_gun']:.2f} TL/baş")
            c2.metric("Süt Başına Maliyet", _fmt_metric(stats["maliyet_tl_L_sut"], ".2f", " TL/L"))
            c3.metric("Bazal CH₄ (Niu Eq. 23)", f"{niu_ch4:.1f} g/gün")
            c4.metric("Kaba Yem Oranı", f"%{stats['kaba_yem_orani_pct']:.1f}")
            c5.metric("peNDF > 1.18 mm", f"%{stats['pendf_1_18_pct']:.1f}")

            tmr_df = _build_tmr_dataframe(opt_result, feeds_df)
            col_l, col_r = st.columns([1.15, 1.0])
            with col_l:
                fig_tmr = go.Figure()
                fig_tmr.add_trace(
                    go.Bar(
                        name="Yaş Miktar (kg/gün)",
                        y=tmr_df["Hammadde"],
                        x=tmr_df["Yaş (kg/gün)"],
                        orientation="h",
                        marker_color=ACCENT_GREEN,
                    )
                )
                fig_tmr.add_trace(
                    go.Bar(
                        name="KM Miktar (kg/gün)",
                        y=tmr_df["Hammadde"],
                        x=tmr_df["KM (kg/gün)"],
                        orientation="h",
                        marker_color=ACCENT_CYAN,
                    )
                )
                fig_tmr.update_layout(barmode="group", yaxis={"autorange": "reversed"})
                fig_tmr.update_xaxes(title_text="kg / baş / gün")
                st.plotly_chart(
                    _style_plotly(fig_tmr, "TMR Hammadde Bileşimi (Yaş vs. KM kg)", height=380),
                    use_container_width=True,
                )
            with col_r:
                st.plotly_chart(
                    _make_pareto_figure(
                        pareto_pts, float(stats["maliyet_tl_gun"]), niu_ch4, float(alpha), height=380
                    ),
                    use_container_width=True,
                )

            st.subheader("Hammadde Detay Tablosu")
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

            st.subheader(
                f"3 Kademeli Veteriner Skor Kartı "
                f"(Uygulanan Güvenlik Payı: %{scorecard['uygulanan_guvenlik_payi_pct']:.1f})"
            )
            sc1, sc2, sc3 = st.columns([1.1, 1.1, 0.9])
            with sc1:
                st.markdown("**1. Sert Kısıtlar**")
                hard_rows = [
                    {
                        "Kısıt": k,
                        "Değer": round(float(v["deger"]), 3),
                        "Alt": round(float(v["min"]), 3),
                        "Üst": round(float(v["maks"]), 3),
                        "Durum": v["durum"],
                    }
                    for k, v in scorecard["sert_kisitlar"].items()
                ]
                st.dataframe(pd.DataFrame(hard_rows), use_container_width=True, hide_index=True, height=280)
            with sc2:
                st.markdown("**2. Besleme Hedefleri**")
                target_rows = [
                    {
                        "Gösterge": k,
                        "Değer": round(float(v["deger"]), 3),
                        "Hedef Min": round(float(v["hedef_min"]), 3),
                        "Hedef Maks": round(float(v["hedef_maks"]), 3),
                        "Durum": v["durum"],
                    }
                    for k, v in scorecard["besleme_hedefleri"].items()
                ]
                st.dataframe(pd.DataFrame(target_rows), use_container_width=True, hide_index=True, height=280)
            with sc3:
                st.markdown("**3. Klinik Riskler (Ön Tarama)**")
                sara = scorecard["klinik_riskler"]["sara_riski"]
                cap = scorecard["klinik_riskler"]["ca_p_dengesi"]
                st.metric("SARA Risk Seviyesi", sara["seviye"], delta=f"Puan: {sara['sara_risk_puani']}")
                st.metric("Ca:P Dengesi", cap["durum"], delta=f"Oran: {cap['ca_p_orani']:.2f}")
                if sara["tetikleyiciler"]:
                    for trg in sara["tetikleyiciler"]:
                        st.caption(f"• {trg}")
                else:
                    st.caption("• Rasyon temelli SARA tetikleyicisi saptanmadı.")
                for cw in cap["uyarilar"]:
                    st.warning(cw)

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
            m1, m2, m3, m4 = st.columns(4)
            m1.metric(
                "Katkılı CH₄ (g/baş/gün)",
                _fmt_metric(additive_result["yeni_ch4_g_day"], ".1f", " g/gün"),
                delta=(
                    f"-{additive_result['net_ch4_azalma_pct']:.2f}%"
                    if additive_result["net_ch4_azalma_pct"] is not None
                    else None
                ),
            )
            m2.metric(
                "Yıllık Sürü CO₂e Azaltımı",
                _fmt_metric(herd_result["yillik_azaltilan_ton_co2e"], ".2f", " ton/yıl"),
            )
            m3.metric(
                "Günlük Katkı Maliyeti (baş)",
                _fmt_metric(additive_result["toplam_katki_maliyeti_tl_gun"], ".2f", " TL"),
            )
            m4.metric(
                "Karbon Başabaş Fiyatı (net)",
                _fmt_metric(herd_result["net_basabas_karbon_fiyati_tl_ton_co2e"], ".0f", " TL/tCO₂e"),
            )

            e1, e2, e3 = st.columns(3)
            e1.metric(
                "Günlük Süt Geliri Etkisi (baş)",
                _fmt_metric(-float(herd_result["gunluk_sut_gelir_kaybi_bas_tl"]), "+.2f", " TL"),
            )
            e2.metric(
                "Net Günlük Sürü Etkisi",
                _fmt_metric(herd_result["gunluk_net_ekonomik_maliyet_suru_tl"], ".2f", " TL/sürü"),
            )
            e3.metric(
                "DMI Kaynaklı Yem Etkisi (baş)",
                _fmt_metric(herd_result["gunluk_dmi_yem_etkisi_bas_tl"], "+.2f", " TL"),
            )

            g_left, g_right = st.columns(2)
            with g_left:
                fig_ch4 = go.Figure(
                    data=[
                        go.Bar(
                            x=["Bazal Rasyon", "Katkılı Senaryo"],
                            y=[
                                base_ch4,
                                float(additive_result["yeni_ch4_g_day"])
                                if additive_result["yeni_ch4_g_day"] is not None
                                else 0.0,
                            ],
                            marker_color=["#475569", ACCENT_GREEN],
                        )
                    ]
                )
                fig_ch4.update_yaxes(title_text="g CH₄ / gün")
                st.plotly_chart(
                    _style_plotly(fig_ch4, "Bazal vs. Katkılı Günlük Enterik Metan", height=340),
                    use_container_width=True,
                )
            with g_right:
                add_cost_val = additive_result["toplam_katki_maliyeti_tl_gun"]
                econ_labels = ["DMI Yem Etkisi", "Süt Gelir Kaybı/Kazancı"]
                econ_vals = [
                    float(herd_result["gunluk_dmi_yem_etkisi_bas_tl"]),
                    float(herd_result["gunluk_sut_gelir_kaybi_bas_tl"]),
                ]
                if add_cost_val is not None:
                    econ_labels.insert(0, "Katkı Maliyeti")
                    econ_vals.insert(0, float(add_cost_val))
                if herd_result["gunluk_net_ekonomik_maliyet_bas_tl"] is not None:
                    econ_labels.append("Net Etki (baş)")
                    econ_vals.append(float(herd_result["gunluk_net_ekonomik_maliyet_bas_tl"]))
                fig_econ = go.Figure(
                    data=[
                        go.Bar(
                            x=econ_labels,
                            y=econ_vals,
                            marker_color=[ACCENT_RED if v > 0 else ACCENT_GREEN for v in econ_vals],
                        )
                    ]
                )
                fig_econ.update_yaxes(title_text="TL / baş / gün")
                st.plotly_chart(
                    _style_plotly(
                        fig_econ, "Günlük Ekonomik Bileşenler (+ Maliyet / - Kazanç)", height=340
                    ),
                    use_container_width=True,
                )

            for kw in additive_result["kirmizi_uyarilar"]:
                st.error(kw)
            for uw in additive_result["uyarilar"]:
                st.warning(uw)
            for hw in herd_result.get("uyarilar", []):
                st.info(hw)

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
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("SARA Riski", risk_badge)
            k2.metric(
                "Plaizier (<5.6)",
                f"{bolus_summary['ph_istatistikleri']['ph_5_6_alti_dk']:.0f} dk",
                delta="Uygulanabilir" if bolus_summary["plaizier_2008_uygulanabilir"] else "Retikülerde pasif",
            )
            k3.metric(
                "Zebeli (<5.8 / <6.0)",
                f"{bolus_summary['ph_istatistikleri']['ph_5_8_alti_dk']:.0f} / "
                f"{bolus_summary['ph_istatistikleri']['ph_6_0_alti_dk']:.0f} dk",
            )
            if bolus_summary["sicaklik_istatistikleri"] is not None:
                ts = bolus_summary["sicaklik_istatistikleri"]
                k4.metric("Su İçme Olayı", f"{ts['su_icme_olayi_sayisi']} kez")
                k5.metric(
                    "Fizyolojik Ort. Sıcaklık",
                    f"{ts['ortalama_fizyolojik_c']:.2f} °C",
                    delta="Isı Stresi/Ateş!" if ts["isi_stresi_veya_ates_uyarisi"] else "Normal",
                )
            else:
                k4.metric("Su İçme Olayı", "Veri yok")
                k5.metric("Anomali Sayısı", f"{anomaly_res['anomali_sayisi']}")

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
                _style_plotly(
                    fig_bolus,
                    f"24 Saatlik Bolus Telemetrisi & Anomali Tespiti ({anomaly_res['anomali_sayisi']} nokta)",
                    height=390,
                ),
                use_container_width=True,
            )
            for bw in bolus_summary["uyarilar"]:
                st.warning(bw)
            for act in bolus_summary["klinik_aksiyon_onerileri"]:
                st.caption(f"• {act}")

        st.divider()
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
            mc1, mc2, mc3 = st.columns(3)
            mc1.metric(
                "Bileşik Mikrobiyom Sağlık Skoru",
                f"{microbiome_result['mikrobiyom_saglik_skoru_0_100']:.1f} / 100",
            )
            mc2.metric(
                "Tahmini Asetat:Propiyonat (proxy)",
                f"{microbiome_result['tahmini_asetat_propiyonat_orani']:.2f}",
            )
            mc3.metric("H₂ Yutak Dengesi", microbiome_result["h2_yutak_dengesi"])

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
            r_col, d_col = st.columns([1.0, 1.1])
            with r_col:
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
                        bgcolor=BG_SURFACE,
                        radialaxis=dict(
                            visible=True,
                            range=[0, 100],
                            gridcolor="rgba(148,163,184,0.18)",
                        ),
                        angularaxis=dict(gridcolor="rgba(148,163,184,0.18)"),
                    )
                )
                st.plotly_chart(
                    _style_plotly(fig_mic, "4 Fonksiyonel Rumen Grubu (Proxy, 0–100)", height=360),
                    use_container_width=True,
                )
            with d_col:
                st.markdown('<div class="rm-section-label">Mekanizma Detayları</div>', unsafe_allow_html=True)
                for lbl, key in zip(grp_labels, grp_keys):
                    st.write(
                        f"**{lbl}** — `{fg[key]['skor']:.1f}/100` · `{fg[key]['yon']}`  \n"
                        f"<span style='color:{TEXT_MUTED};font-size:0.86rem;'>{fg[key]['mekanizma_notu']}</span>",
                        unsafe_allow_html=True,
                    )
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
            ml1, ml2, ml3, ml4 = st.columns(4)
            ml1.metric("Hibrit ML Tahmini", f"{ml_result['ml_ch4_g_gun']:.1f} g/gün")
            ml2.metric("%80 Kalibre Aralık", f"{iv['alt_g_gun']:.1f} – {iv['ust_g_gun']:.1f} g")
            ml3.metric(
                "Eğitim Aralığı (OOD)",
                "🟢 Aralık İçinde" if ml_result["egitim_araligi_icinde"] else "🟠 Aralık Dışı (OOD)",
            )
            ml4.metric(
                "Gerçek Veri Doğrulaması",
                "Hayır (Surrogate)" if not ml_result["gercek_veri_dogrulamasi_yapildi"] else "Evet",
            )

            for mw in ml_result["uyarilar"]:
                st.warning(mw)
            st.markdown(
                f"""
                <div class="rm-callout">
                    {ml_result['veri_kaynagi_notu']}<br/>
                    <strong>Holdout Test Metrikleri:</strong>
                    <code>R² = {mm['r2']:.3f}</code> ·
                    <code>MAE = {mm['mae_g_day']:.2f} g/gün</code> ·
                    <code>RMSE = {mm['rmse_g_day']:.2f} g/gün</code> ·
                    <code>RMSPE = %{mm['rmspe_pct']:.2f}</code> ·
                    <code>%80 Conformal Kapsama = %{mm['kapsama_orani_80_pct']*100:.1f}</code>
                </div>
                """,
                unsafe_allow_html=True,
            )

            ml_l, ml_r = st.columns(2)
            with ml_l:
                st.plotly_chart(
                    _make_model_comparison_figure(methane, ml_result, height=350),
                    use_container_width=True,
                )
            with ml_r:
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
                    _style_plotly(fig_imp, "Hibrit ML Özellik Önemi", height=350),
                    use_container_width=True,
                )

            st.divider()
            st.subheader("Reçete ve Rapor Dışa Aktarımı")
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
            )


if __name__ == "__main__":
    main()

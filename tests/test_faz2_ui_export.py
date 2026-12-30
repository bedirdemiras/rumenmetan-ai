"""Export (CSV/PDF), dark theme config, and 5-view Streamlit AppTest smoke tests (v2.4)."""

from __future__ import annotations

import py_compile
import tomllib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src import (
    AnimalProfile,
    build_prescription_pdf_bytes,
    build_ration_csv_bytes,
    evaluate_additive_herd_scenario,
    evaluate_bolus_sara_risk,
    evaluate_microbiome_modulation,
    generate_synthetic_bolus_day,
    get_default_hybrid_model,
    load_additives,
    load_constraints,
    load_feeds,
    optimize_ration,
)

EXPECTED_NAV_VIEWS = (
    "Ana Panel",
    "Rasyon Optimizasyonu",
    "Doğal Katkılar & Ekonomi",
    "Mikrobiyom & Canlı Bolus",
    "Hibrit ML & Reçete",
)


@pytest.fixture(scope="module")
def export_context():
    feeds = load_feeds()
    additives = load_additives()
    constraints = load_constraints()
    profile = AnimalProfile()
    opt = optimize_ration(profile, feeds, constraints, alpha=0.5, safety_margin_pct=0.0)
    assert opt["feasible"] is True
    base_ch4 = float(opt["methane"]["niu_eu_animal_c"]["ch4_g_day"])
    scen = evaluate_additive_herd_scenario(
        base_ch4_g_day=base_ch4,
        ration_stats=opt["ration_stats"],
        animal_profile=profile,
        selected_ids=["kondanse_tanenler_ct", "esansiyel_yag_karisimlari_eo"],
        mode="tr_saha",
        tannin_cost_tier="saf_ozut",
        herd_size=100,
        milk_price_tl_L=17.5,
        additives_data=additives,
    )
    bolus = generate_synthetic_bolus_day("saglikli", seed=42)
    bolus_sum = evaluate_bolus_sara_risk(
        bolus["ph_serisi"],
        temp_series=bolus["sicaklik_c_serisi"],
        sensor_location="retikuler",
        constraints=constraints,
    )
    micro = evaluate_microbiome_modulation(
        opt["ration_stats"],
        additive_result=scen["katki_sonucu"],
        bolus_summary=bolus_sum,
    )
    ml_res = get_default_hybrid_model().predict(
        opt["ration_stats"],
        profile,
        mean_rumen_ph=bolus_sum["ph_istatistikleri"]["ortalama"],
    )
    return {
        "feeds": feeds,
        "constraints": constraints,
        "profile": profile,
        "opt": opt,
        "additive": scen["katki_sonucu"],
        "herd": scen["suru_ekonomisi"],
        "microbiome": micro,
        "ml": ml_res,
    }


def test_build_ration_csv_bytes_utf8_sig_and_infeasible_error(export_context) -> None:
    csv_bytes = build_ration_csv_bytes(
        export_context["opt"],
        feeds_df=export_context["feeds"],
        additive_result=export_context["additive"],
        herd_result=export_context["herd"],
    )
    assert csv_bytes.startswith(b"\xef\xbb\xbf")
    text = csv_bytes.decode("utf-8-sig")
    assert "TMR HAMMADDE BİLEŞİMİ" in text
    assert "TOPLAM" in text
    assert "Mısır Silajı" in text or "Yonca Kuru Otu" in text or "Buğday" in text
    assert "DOĞAL KATKI MADDELERİ ÖZETİ" in text
    assert "SÜRÜ EKONOMİSİ VE KARBON ETKİSİ" in text

    infeas = optimize_ration(
        export_context["profile"],
        export_context["feeds"],
        export_context["constraints"],
        safety_margin_pct=50.0,
    )
    assert infeas["feasible"] is False
    with pytest.raises(ValueError, match="feasible=False"):
        build_ration_csv_bytes(infeas)


def test_build_prescription_pdf_bytes_valid_pdf_minimal_and_full(export_context) -> None:
    pdf_min = build_prescription_pdf_bytes(
        animal_profile=export_context["profile"],
        opt_result=export_context["opt"],
        feeds_df=export_context["feeds"],
        mode="tr_saha",
    )
    assert pdf_min.startswith(b"%PDF-")
    assert len(pdf_min) > 1500

    pdf_full = build_prescription_pdf_bytes(
        animal_profile=export_context["profile"],
        opt_result=export_context["opt"],
        feeds_df=export_context["feeds"],
        additive_result=export_context["additive"],
        herd_result=export_context["herd"],
        microbiome_result=export_context["microbiome"],
        ml_result=export_context["ml"],
        mode="arge_simulasyon",
    )
    assert pdf_full.startswith(b"%PDF-")
    assert len(pdf_full) > len(pdf_min)

    infeas = optimize_ration(
        export_context["profile"],
        export_context["feeds"],
        export_context["constraints"],
        safety_margin_pct=50.0,
    )
    with pytest.raises(ValueError, match="feasible=False"):
        build_prescription_pdf_bytes(export_context["profile"], infeas)


def test_app_py_compiles_and_streamlit_apptest_smoke() -> None:
    root = Path(__file__).resolve().parent.parent
    config_path = root / ".streamlit" / "config.toml"
    assert config_path.is_file()
    cfg = tomllib.loads(config_path.read_text(encoding="utf-8"))
    assert cfg["theme"] == {
        "base": "dark",
        "primaryColor": "#22C55E",
        "backgroundColor": "#090D16",
        "secondaryBackgroundColor": "#0E1525",
        "textColor": "#F8FAFC",
        "font": "sans serif",
    }

    app_path = root / "app.py"
    py_compile.compile(str(app_path), doraise=True)

    at = AppTest.from_file(str(app_path))
    at.run(timeout=30)
    assert not at.exception
    assert at.session_state["active_view"] == "Ana Panel"

    # Iterate through all 5 sidebar navigation views
    nav_radio = next(r for r in at.sidebar.radio if list(r.options) == list(EXPECTED_NAV_VIEWS))
    for view_name in EXPECTED_NAV_VIEWS:
        nav_radio.set_value(view_name).run(timeout=30)
        assert not at.exception, f"Exception on view '{view_name}': {at.exception}"

    # Switch to R&D scenario button on additives view (tests Asparagopsis + CT 30 g)
    nav_radio.set_value("Doğal Katkılar & Ekonomi").run(timeout=30)
    assert not at.exception
    rd_btn = next(b for b in at.button if "Ar-Ge Maksimum" in b.label)
    rd_btn.click().run(timeout=30)
    assert not at.exception

    # Switch back to High Yield TR scenario (tests Asparagopsis cleanup + slider clamping)
    hy_btn = next(b for b in at.button if "42 L" in b.label)
    hy_btn.click().run(timeout=30)
    assert not at.exception

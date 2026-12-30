"""Phase 2 Step 2.1 core ruminant methane optimization package."""

from .data_loader import (
    EXPECTED_FEED_COLUMNS,
    EXPECTED_SELECTABLE_ADDITIVE_IDS,
    EXPECTED_VERSION,
    get_selectable_additives,
    load_additives,
    load_constraints,
    load_feeds,
)
from .methane_engine import (
    AnimalProfile,
    apply_additives,
    calculate_animal_requirements,
    calculate_herd_impact,
    evaluate_additive_herd_scenario,
    evaluate_ration_nutrients,
    predict_enteric_methane,
)
from .microbiome_clinical import (
    evaluate_bolus_sara_risk,
    evaluate_microbiome_modulation,
    generate_synthetic_bolus_day,
)
from .ml_model import (
    HybridMethaneMLModel,
    detect_bolus_anomalies,
    generate_physics_informed_cohort,
    get_default_hybrid_model,
)
from .optimizer import evaluate_three_tier_scorecard, optimize_ration
from .report_export import build_prescription_pdf_bytes, build_ration_csv_bytes

__all__ = [
    "EXPECTED_VERSION",
    "EXPECTED_FEED_COLUMNS",
    "EXPECTED_SELECTABLE_ADDITIVE_IDS",
    "AnimalProfile",
    "load_feeds",
    "load_additives",
    "load_constraints",
    "get_selectable_additives",
    "calculate_animal_requirements",
    "evaluate_ration_nutrients",
    "predict_enteric_methane",
    "apply_additives",
    "calculate_herd_impact",
    "evaluate_additive_herd_scenario",
    "optimize_ration",
    "evaluate_three_tier_scorecard",
    "evaluate_bolus_sara_risk",
    "generate_synthetic_bolus_day",
    "evaluate_microbiome_modulation",
    "HybridMethaneMLModel",
    "generate_physics_informed_cohort",
    "detect_bolus_anomalies",
    "get_default_hybrid_model",
    "build_ration_csv_bytes",
    "build_prescription_pdf_bytes",
]

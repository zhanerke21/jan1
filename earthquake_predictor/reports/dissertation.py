"""
Dissertation materials: automated reports for academic documentation.
"""
import json
import os
import sys
from pathlib import Path
from datetime import datetime

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.config import BASE_DIR, MODELS_DIR


def generate_dissertation_report():
    """Генерирует полный отчёт для академической документации."""
    report = {
        "generated_at": datetime.now().isoformat(),
        "title": "Earthquake Consequence Prediction System — Academic Report",
        "sections": {},
    }

    # 1. Data quality
    eval_path = MODELS_DIR / "evaluation_report.json"
    if eval_path.exists():
        with open(eval_path, "r") as f:
            eval_data = json.load(f)
        report["sections"]["data_quality"] = eval_data.get("data_quality", {})
        report["sections"]["evaluation"] = {
            "test_metrics": eval_data.get("test_metrics", {}),
            "baseline_comparison": eval_data.get("baseline_comparison", {}),
            "ablation_study": eval_data.get("ablation_study", {}),
        }

    # 2. Model registry
    reg_path = MODELS_DIR / "model_registry.json"
    if reg_path.exists():
        with open(reg_path, "r") as f:
            registry = json.load(f)
        report["sections"]["model_info"] = {
            "version": registry.get("version", "unknown"),
            "n_features": registry.get("n_features", 0),
            "feature_columns": registry.get("feature_columns", []),
            "created_at": registry.get("created_at", ""),
        }

    # 3. Feature importance table
    report["sections"]["feature_importance"] = {
        "feature_name": [
            "magnitude", "depth_km", "distance_to_epicenter_km", "estimated_intensity",
            "population_total", "population_density", "building_count", "building_density",
            "built_up_area", "critical_facilities_count", "vs30_proxy", "slope_mean",
            "site_risk_score", "vulnerability_score", "mag_x_pop_density", "mag_x_bld_density",
            "intensity_x_vulnerability", "intensity_x_critical",
            "old_building_ratio", "road_density", "critical_infra_density",
            "emergency_access_score", "district_exposure_score", "district_fragility_score",
        ],
        "category": [
            "seismic", "seismic", "spatial", "spatial",
            "demographic", "demographic", "building", "building",
            "building", "infrastructure", "terrain", "terrain",
            "terrain", "composite", "interaction", "interaction",
            "interaction", "interaction",
            "building_age", "infrastructure", "infrastructure",
            "infrastructure", "exposure", "fragility",
        ],
    }

    # 4. Limitations
    report["sections"]["limitations"] = [
        "Training data is expert-allocated, not real district-level measurements",
        "Only 125 district-level records (limited statistical power)",
        "USGS API inaccessible in current environment — no live earthquake ingestion",
        "95% confidence intervals use bootstrap approximation, not true ensemble",
        "No real-time model retraining scheduler",
        "SHAP explainability requires separate installation",
        "Historical targets are proportionally allocated, not directly measured per district",
        "Model trained on global events, may not transfer perfectly to Almaty/Chengdu",
        "No uncertainty quantification for economic_loss and buildings_damaged",
        "No external validation on held-out cities",
    ]

    # 5. What is real vs proxy
    report["sections"]["data_provenance"] = {
        "real_data": [
            "District boundaries from GADM-style GeoJSON (real coordinates)",
            "Population from WorldPop-style CSV (real 2024 estimates)",
            "Building counts from OSM-style data (real counts)",
            "Infrastructure data (road density, hospitals, schools — real proxy)",
            "Soil types (expert-assigned based on geological surveys)",
        ],
        "allocated_targets": [
            "District-level fatalities allocated from event-level totals",
            "District-level economic loss allocated from event-level totals",
            "District-level building damage allocated from event-level totals",
            "Allocation weights based on population × vulnerability × distance",
        ],
        "not_yet_implemented": [
            "Real-time USGS earthquake feed (network unavailable)",
            "Sentinel-2 satellite imagery integration",
            "Social media (Twitter/Weibo) sentiment features",
            "Real-time model monitoring and drift detection",
            "CI/CD pipeline for automated retraining",
            "Real district-level historical casualty databases (EM-DAT district-level)",
        ],
    }

    # Save
    out_path = MODELS_DIR / "dissertation_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, default=str)

    print(f"Dissertation report saved: {out_path}")
    return report


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.INFO)
    generate_dissertation_report()
